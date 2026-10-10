import torch
import torch.nn as nn


class CointegrationScorer(nn.Module):


    def __init__(self, d_model):
        super(CointegrationScorer, self).__init__()
        self.W_u = nn.Linear(d_model, d_model)
        self.mlp_coint = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1),
            nn.Sigmoid()
        )

    def forward(self, freq_features, batch_size, num_channels):


        B, C = batch_size, num_channels
        _, N, D = freq_features.shape
        freq_proj = self.W_u(freq_features)
        freq_agg = freq_proj.mean(dim=1)
        freq_agg = freq_agg.view(B, C, D)
        freq_i = freq_agg.repeat_interleave(C, dim=1)
        freq_j = freq_agg.repeat(1, C, 1)
        pair_features = torch.cat([freq_i, freq_j], dim=-1)
        coint_flat = self.mlp_coint(pair_features).squeeze(-1)
        coint_matrix = coint_flat.view(B, C, C)
        return coint_matrix


class SpectralCointegrationGraph(nn.Module):


    def __init__(self, d_model, dropout=0.1, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.symmetrize = True
        self.add_self_loop = True


        self.msg_proj = nn.Linear(d_model, d_model)

        self.reasoning_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self.msg_scale = nn.Parameter(torch.tensor(0.3))

        self.self_loop_weight = nn.Parameter(torch.tensor(1.0))

    def _normalize_A_gcn(self, A):
        A = torch.relu(A)
        deg = A.sum(dim=-1).clamp_min(self.eps)
        deg_inv_sqrt = deg.rsqrt()
        A_norm = deg_inv_sqrt.unsqueeze(-1) * A * deg_inv_sqrt.unsqueeze(-2)
        A_norm = torch.nan_to_num(A_norm, nan=0.0, posinf=0.0, neginf=0.0)
        return A_norm

    def forward(self, x, coint_matrix, batch_size, num_channels):


        BC, N, D = x.shape
        B, C = batch_size, num_channels
        assert BC == B * C, f"BC mismatch: got {BC}, expect {B*C}"

        x_bcnd = x.view(B, C, N, D)


        A = torch.nan_to_num(coint_matrix, nan=0.0, posinf=1.0, neginf=0.0)
        if self.symmetrize:
            A = 0.5 * (A + A.transpose(1, 2))
        if self.add_self_loop:
            I = torch.eye(C, device=A.device, dtype=A.dtype).unsqueeze(0)
            A = A + self.self_loop_weight * I
        A_norm = self._normalize_A_gcn(A)


        x_flat = x_bcnd.view(B, C, N * D)
        msg_flat = torch.bmm(A_norm, x_flat)
        msg = msg_flat.view(B, C, N, D)

        msg = msg.permute(0, 2, 1, 3).contiguous()
        x_bncd = x_bcnd.permute(0, 2, 1, 3).contiguous()

        msg = self.msg_proj(msg)
        msg = self.dropout(msg)
        msg = self.msg_scale * msg


        gate = self.reasoning_gate(torch.cat([x_bncd, msg], dim=-1))
        out = gate * x_bncd + (1.0 - gate) * msg
        out = self.norm(out)

        return out.permute(0, 2, 1, 3).contiguous().view(BC, N, D)


class CrossVariableTransformer(nn.Module):


    def __init__(self, d_model, num_heads=4, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=num_heads,
            dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, int(d_model * 2)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(d_model * 2), d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, B, C):
        N, D = x.shape[1], x.shape[2]
        x_bcnd = x.view(B, C, N, D)
        qkv = x_bcnd.transpose(1, 2).reshape(B * N, C, D)

        attn_out, _ = self.attn(qkv, qkv, qkv)
        qkv = self.norm1(qkv + attn_out)

        ffn_out = self.ffn(qkv)
        qkv = self.norm2(qkv + ffn_out)

        out = qkv.view(B, N, C, D).transpose(1, 2).reshape(B * C, N, D)
        return out
