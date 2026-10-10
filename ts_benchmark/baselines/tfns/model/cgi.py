import torch
import torch.nn as nn


class CrossAttention(nn.Module):
    def __init__(self, d_model, num_heads=4, dropout=0.1):
        super(CrossAttention, self).__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=num_heads,
            dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value):
        attn_out, _ = self.attention(query, key, value)
        out = query + self.dropout(attn_out)
        out = self.norm(out)
        return out


class CredibilityGatedInteraction(nn.Module):


    def __init__(self, d_model, num_heads=4, dropout=0.1):
        super(CredibilityGatedInteraction, self).__init__()


        self.time_to_freq = CrossAttention(d_model, num_heads, dropout)
        self.freq_to_time = CrossAttention(d_model, num_heads, dropout)


        self.gate_time = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )
        nn.init.constant_(self.gate_time[0].bias, 0.0)
        self.gate_freq = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )

        self.norm_time = nn.LayerNorm(d_model)
        self.norm_freq = nn.LayerNorm(d_model)

    def forward(self, H_time, H_freq, drift_patch):


        H_time_from_freq = self.freq_to_time(H_time, H_freq, H_freq)
        H_freq_from_time = self.time_to_freq(H_freq, H_time, H_time)


        gate_t = self.gate_time(torch.cat([H_time, H_time_from_freq], dim=-1))
        gate_f = self.gate_freq(torch.cat([H_freq, H_freq_from_time], dim=-1))


        if drift_patch is not None:
            reliability = (1.0 - drift_patch).clamp(0.1, 1.0) ** 2.75
        else:
            reliability = torch.ones_like(gate_t[..., :1])


        gate_eff = torch.minimum(gate_t, reliability)

        H_time_enhanced = self.norm_time(H_time + gate_eff * (H_time_from_freq - H_time))
        H_freq_enhanced = self.norm_freq(H_freq + gate_f * (H_freq_from_time - H_freq))

        return H_time_enhanced, H_freq_enhanced


class MultiLayerCGI(nn.Module):
    def __init__(self, d_model, num_heads=4, dropout=0.1, num_layers=2):
        super().__init__()
        self.layers = nn.ModuleList([
            CredibilityGatedInteraction(d_model, num_heads, dropout)
            for _ in range(num_layers)
        ])

    def forward(self, H_time, H_freq, drift_patch):
        for layer in self.layers:
            H_time, H_freq = layer(H_time, H_freq, drift_patch)
        return H_time, H_freq
