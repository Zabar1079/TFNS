import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralDriftEstimation(nn.Module):


    def __init__(self, freq_len, d_model=32, align_mode='backward'):
        super(SpectralDriftEstimation, self).__init__()
        self.freq_len = freq_len
        self.align_mode = align_mode


        self.drift_scorer = nn.Sequential(
            nn.Linear(freq_len, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1),
            nn.Sigmoid()
        )
        for p in self.drift_scorer.parameters():
            p.requires_grad_(False)

    def forward(self, patch_freq):


        BC, N, freq_dim = patch_freq.shape

        if N < 2:
            return torch.zeros(BC, N, freq_dim, device=patch_freq.device)


        freq_normalized = patch_freq / (patch_freq.sum(dim=-1, keepdim=True) + 1e-8)

        drift_diff = torch.abs(freq_normalized[:, 1:, :] - freq_normalized[:, :-1, :])


        if self.align_mode == 'backward':
            drift_map = F.pad(drift_diff, (0, 0, 1, 0), mode='replicate')
        else:
            drift_padded = F.pad(drift_diff, (0, 0, 1, 1), mode='replicate')
            drift_map = 0.5 * (drift_padded[:, :-1, :] + drift_padded[:, 1:, :])


        mu = drift_map.mean(dim=(-1, -2), keepdim=True)
        std = drift_map.std(dim=(-1, -2), keepdim=True) + 1e-8
        drift_map = torch.sigmoid((drift_map - mu) / std)

        return drift_map


class SpectralPurification(nn.Module):


    def __init__(self, freq_len, top_k=5,
                 alpha=0.5, beta=1.0, floor_weight=0.1):
        super(SpectralPurification, self).__init__()
        self.top_k = top_k
        self.freq_len = freq_len
        self.alpha = alpha
        self.beta = beta
        self.floor_weight = floor_weight

    def forward(self, patch_freq_magnitude, drift_map):


        BC, N, freq_dim = patch_freq_magnitude.shape
        drift_map = drift_map.clamp(0, 1)


        freq_positions = torch.arange(freq_dim, device=patch_freq_magnitude.device, dtype=patch_freq_magnitude.dtype) / freq_dim
        low_freq_bias = (1 - freq_positions).view(1, 1, freq_dim)


        energy = patch_freq_magnitude
        drift_patch = drift_map.mean(dim=-1, keepdim=True)
        mean_energy = energy.mean(dim=-1, keepdim=True)
        adjusted_score = (energy * (1 - self.alpha * drift_map) +
                            self.beta * low_freq_bias * drift_patch * mean_energy)


        k = min(self.top_k, freq_dim)
        _, topk_indices = torch.topk(adjusted_score, k, dim=-1)


        freq_mask = torch.full((BC, N, freq_dim), self.floor_weight,
                                device=patch_freq_magnitude.device,
                                dtype=patch_freq_magnitude.dtype)
        freq_mask.scatter_(dim=-1, index=topk_indices, value=1.0)


        freq_mask = freq_mask.clone()
        freq_mask[..., :1] = 1.0

        return freq_mask


class FrequencyLocalEmbedding(nn.Module):


    def __init__(self, seq_len, patch_len, stride, d_model, dropout=0.1):
        super(FrequencyLocalEmbedding, self).__init__()

        self.seq_len = seq_len
        self.patch_len = patch_len
        self.stride = stride
        self.freq_len = patch_len // 2 + 1
        self.d_model = d_model

        self.patch_num = int((seq_len - patch_len) / stride + 2)

        self.spectrum_proj = nn.Linear(self.freq_len * 2, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, self.patch_num, d_model) * 0.02)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.padding_patch_layer = nn.ReplicationPad1d((0, stride))

    def get_patch_spectrum(self, x):
        BC, L = x.shape
        x_padded = self.padding_patch_layer(x.unsqueeze(1)).squeeze(1)
        patches = x_padded.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        patch_freq_complex = torch.fft.rfft(patches, dim=-1)
        patch_freq_magnitude = torch.abs(patch_freq_complex)
        return patch_freq_complex, patch_freq_magnitude

    def embed_filtered_spectrum(self, patch_freq_complex):
        freq_real = patch_freq_complex.real
        freq_imag = patch_freq_complex.imag
        freq_features = torch.cat([freq_real, freq_imag], dim=-1)
        freq_embed = self.spectrum_proj(freq_features)
        freq_embed = freq_embed + self.pos_embed
        freq_embed = self.norm(freq_embed)
        freq_embed = self.dropout(freq_embed)
        return freq_embed

    def forward(self, x, freq_mask=None):
        patch_freq_complex, patch_freq_magnitude = self.get_patch_spectrum(x)
        assert patch_freq_magnitude.shape[1] == self.patch_num, \
            f"N mismatch: got {patch_freq_magnitude.shape[1]}, expect {self.patch_num}"
        if freq_mask is not None:
            patch_freq_complex = torch.where(
                freq_mask,
                patch_freq_complex,
                torch.zeros_like(patch_freq_complex)
            )
        freq_embed = self.embed_filtered_spectrum(patch_freq_complex)
        return freq_embed, patch_freq_magnitude
