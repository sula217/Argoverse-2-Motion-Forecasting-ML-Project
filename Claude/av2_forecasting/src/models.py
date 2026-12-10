"""Neural forecasting models (PyTorch).

All models take a batch dict and return
    traj   [B, K, 60, 2]  K candidate future trajectories (agent frame, metres)
    logits [B, K]         unnormalised mode scores (softmax -> probabilities)

MLPForecaster     - flattened focal history -> MLP              (no context)
LSTMForecaster    - LSTM encoder over focal history -> MLP head (no context)
ContextForecaster - LSTM agent/neighbour encoders + PointNet lane encoder,
                    fused with a Transformer encoder (self-attention over the
                    agent, neighbour and lane tokens), multi-modal MLP head.
                    Social / map context can be switched off for ablations.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import OBS_LEN, PRED_LEN, AGENT_FEAT_DIM, NUM_TYPES

# Inputs are in metres / m/s; dividing by a fixed scale keeps them ~O(1).
FEAT_SCALE = torch.tensor([10.0, 10.0, 10.0, 10.0, 1.0, 1.0])
POS_SCALE = 10.0


def _mlp(i, h, o, n_layers=2, dropout=0.1):
    layers, d = [], i
    for _ in range(n_layers):
        layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(dropout)]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class MultiModalHead(nn.Module):
    """Maps an embedding to K trajectories + K logits."""

    def __init__(self, d, k, hidden=256):
        super().__init__()
        self.k = k
        self.traj = _mlp(d, hidden, k * PRED_LEN * 2)
        self.score = _mlp(d, hidden // 2, k, n_layers=1)

    def forward(self, z):
        traj = self.traj(z).view(-1, self.k, PRED_LEN, 2) * POS_SCALE
        return traj, self.score(z)


def _agent_input(hist, hist_mask):
    x = hist / FEAT_SCALE.to(hist.device)
    return torch.cat([x, hist_mask.unsqueeze(-1).float()], dim=-1)   # [..., T, 7]


class MLPForecaster(nn.Module):
    def __init__(self, k=6, hidden=256, **_):
        super().__init__()
        self.type_emb = nn.Embedding(NUM_TYPES, 16)
        self.enc = _mlp(OBS_LEN * (AGENT_FEAT_DIM + 1) + 16, hidden, hidden, n_layers=2)
        self.head = MultiModalHead(hidden, k, hidden)

    def forward(self, b):
        x = _agent_input(b["hist"], b["hist_mask"]).flatten(1)
        z = self.enc(torch.cat([x, self.type_emb(b["agent_type"])], dim=-1))
        return self.head(F.relu(z))


class LSTMForecaster(nn.Module):
    def __init__(self, k=6, hidden=128, **_):
        super().__init__()
        self.type_emb = nn.Embedding(NUM_TYPES, 16)
        self.inp = nn.Linear(AGENT_FEAT_DIM + 1, hidden)
        self.lstm = nn.LSTM(hidden, hidden, num_layers=2, batch_first=True, dropout=0.1)
        self.head = MultiModalHead(hidden + 16, k, 256)

    def forward(self, b):
        x = F.relu(self.inp(_agent_input(b["hist"], b["hist_mask"])))
        _, (h, _) = self.lstm(x)
        z = torch.cat([h[-1], self.type_emb(b["agent_type"])], dim=-1)
        return self.head(z)


class LaneEncoder(nn.Module):
    """PointNet-style: shared per-point MLP then max-pool over the polyline."""

    def __init__(self, d):
        super().__init__()
        self.point = _mlp(5, d, d, n_layers=1, dropout=0.0)
        self.out = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, d))

    def forward(self, lane, lane_inter):
        # lane [B, L, P, 2]; per-point features: position, direction, intersection flag
        pos = lane / POS_SCALE
        dirv = torch.diff(lane, dim=2, prepend=lane[:, :, :1])
        dirv = F.normalize(dirv, dim=-1)
        inter = lane_inter[:, :, None, None].expand(-1, -1, lane.shape[2], 1)
        h = self.point(torch.cat([pos, dirv, inter], dim=-1))          # [B, L, P, d]
        g = h.max(dim=2).values
        h = torch.cat([h, g.unsqueeze(2).expand_as(h)], dim=-1)
        return self.out(h).max(dim=2).values                           # [B, L, d]


class ContextForecaster(nn.Module):
    def __init__(self, k=6, hidden=128, n_layers=2, n_heads=4,
                 use_social=True, use_map=True, **_):
        super().__init__()
        self.use_social, self.use_map = use_social, use_map
        d = hidden
        self.type_emb = nn.Embedding(NUM_TYPES, d)
        self.agent_in = nn.Linear(AGENT_FEAT_DIM + 1, d)
        self.agent_lstm = nn.LSTM(d, d, batch_first=True)
        if use_social:
            self.nbr_in = nn.Linear(AGENT_FEAT_DIM + 1, d)
            self.nbr_lstm = nn.LSTM(d, d, batch_first=True)
        if use_map:
            self.lane_enc = LaneEncoder(d)
        self.token_type = nn.Embedding(3, d)  # 0 = focal, 1 = neighbour, 2 = lane
        layer = nn.TransformerEncoderLayer(d, n_heads, dim_feedforward=4 * d, dropout=0.1,
                                           batch_first=True, norm_first=True)
        self.fusion = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.head = MultiModalHead(2 * d, k, 256)

    def _encode_seq(self, inp, lstm, x, mask):
        h, _ = lstm(F.relu(inp(_agent_input(x, mask))))
        return h[:, -1]

    def forward(self, b):
        B = b["hist"].shape[0]
        dev = b["hist"].device
        agent = self._encode_seq(self.agent_in, self.agent_lstm, b["hist"], b["hist_mask"])
        agent = agent + self.type_emb(b["agent_type"])
        tokens = [agent.unsqueeze(1) + self.token_type.weight[0]]
        pad = [torch.zeros(B, 1, dtype=torch.bool, device=dev)]   # True = ignore

        if self.use_social:
            nbr, nm = b["nbr"], b["nbr_mask"]                       # [B, N, T, 6], [B, N, T]
            N = nbr.shape[1]
            e = self._encode_seq(self.nbr_in, self.nbr_lstm,
                                 nbr.flatten(0, 1), nm.flatten(0, 1)).view(B, N, -1)
            e = e + self.type_emb(b["nbr_type"]) + self.token_type.weight[1]
            tokens.append(e)
            pad.append(~nm.any(dim=-1))
        if self.use_map:
            e = self.lane_enc(b["lane"], b["lane_inter"]) + self.token_type.weight[2]
            tokens.append(e)
            pad.append(~b["lane_mask"])

        x = torch.cat(tokens, dim=1)
        fused = self.fusion(x, src_key_padding_mask=torch.cat(pad, dim=1))[:, 0]
        return self.head(torch.cat([agent, fused], dim=-1))


MODELS = {"mlp": MLPForecaster, "lstm": LSTMForecaster, "context": ContextForecaster}


def wta_loss(traj, logits, gt, cls_weight=1.0):
    """Winner-takes-all loss for multi-modal prediction.

    Only the candidate closest to the ground truth (by ADE + FDE) is regressed
    (smooth-L1), so different heads specialise on different manoeuvres instead of
    collapsing to the mean. A cross-entropy term teaches the scores to rank the
    best candidate first.
    """
    err = torch.linalg.norm(traj - gt[:, None], dim=-1)            # [B, K, T]
    dist = err.mean(-1) + err[..., -1]
    best = dist.argmin(dim=1)
    rows = torch.arange(len(gt), device=gt.device)
    reg = F.smooth_l1_loss(traj[rows, best], gt)
    if traj.shape[1] == 1:
        return reg, reg.detach(), torch.zeros((), device=gt.device)
    cls = F.cross_entropy(logits, best)
    return reg + cls_weight * cls, reg.detach(), cls.detach()
