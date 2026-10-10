import torch
import torch.nn as nn

from ..layer.Embed import PatchEmbedding
from ts_benchmark.utils.get_device import get_device

from .components import TimeFFN
from .sce import SpectralDriftEstimation, SpectralPurification, FrequencyLocalEmbedding
from .cgi import MultiLayerCGI
from .scg import CointegrationScorer, SpectralCointegrationGraph, CrossVariableTransformer


class TimeFrequencyFusion(nn.Module):


    def __init__(self, d_model, dropout=0.1):
        super(TimeFrequencyFusion, self).__init__()

        self.fusion = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model)
        )

        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, 2),
            nn.Softmax(dim=-1)
        )

        self.norm = nn.LayerNorm(d_model)

    def forward(self, H_time, H_freq):
        H_concat = torch.cat([H_time, H_freq], dim=-1)
        H_fused = self.fusion(H_concat)
        weights = self.gate(H_concat)
        H_weighted = weights[..., 0:1] * H_time + weights[..., 1:2] * H_freq
        output = self.norm(H_fused + H_weighted)
        return output


class PredictionHead(nn.Module):
    def __init__(self, d_model, patch_num, pred_len, dropout=0.1):
        super(PredictionHead, self).__init__()
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(d_model * patch_num, pred_len)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        x = x.permute(0, 2, 1)
        return x


class TFNS(nn.Module):


    def __init__(self, configs):
        super(TFNS, self).__init__()
        self.device = get_device()
        self.configs = configs

        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.d_model = configs.d_model
        self.num_channels = configs.enc_in

        self.patch_len = configs.patch_len
        self.stride = configs.stride
        self.patch_num = int((self.seq_len - self.patch_len) / self.stride + 2)


        self.patch_embedding = PatchEmbedding(
            self.d_model, self.patch_len, self.stride,
            self.stride, configs.dropout
        )


        self.time_ffn = nn.Sequential(
            nn.Linear(self.d_model, self.d_model * 4),
            nn.GELU(),
            nn.Dropout(configs.dropout),
            nn.Linear(self.d_model * 4, self.d_model),
            nn.Dropout(configs.dropout)
        )
        self.time_norm = nn.LayerNorm(self.d_model)


        self.freq_len = self.patch_len // 2 + 1

        self.freq_local_embedding = FrequencyLocalEmbedding(
            seq_len=self.seq_len,
            patch_len=self.patch_len,
            stride=self.stride,
            d_model=self.d_model,
            dropout=configs.dropout
        )

        self.drift_estimation = SpectralDriftEstimation(
            freq_len=self.freq_len,
            d_model=self.d_model
        )

        self.spectral_purifier = SpectralPurification(
            freq_len=self.freq_len,
            top_k=getattr(configs, 'k', 5)
        )


        self.time_processor = TimeFFN(self.d_model, configs.dropout)


        tfi_layers = getattr(configs, 'tfi_layers', 1)
        self.cgi = MultiLayerCGI(
            d_model=self.d_model,
            num_heads=configs.heads,
            dropout=configs.dropout,
            num_layers=tfi_layers
        )


        self.tf_fusion = TimeFrequencyFusion(
            d_model=self.d_model,
            dropout=configs.dropout
        )


        self.coint_scorer = CointegrationScorer(self.d_model)

        global_freq_len = self.seq_len // 2 + 1
        self.freq_global_proj = nn.Linear(global_freq_len * 2, self.d_model)
        self.freq_global_norm = nn.LayerNorm(self.d_model)
        self.freq_global_dropout = nn.Dropout(configs.dropout)

        self.mlp_delta = nn.Sequential(
            nn.Linear(self.d_model * 3, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, 1),
            nn.Tanh()
        )

        self.mlp_eta = nn.Sequential(
            nn.Linear(self.d_model * 2, self.d_model // 2),
            nn.ReLU(),
            nn.Linear(self.d_model // 2, 1),
            nn.Sigmoid()
        )

        self.eta_base = nn.Parameter(torch.tensor(0.05))


        self.cvt = CrossVariableTransformer(
            d_model=self.d_model,
            num_heads=configs.heads,
            dropout=configs.dropout,
        )

        self.scg = SpectralCointegrationGraph(
            d_model=self.d_model,
            dropout=configs.dropout
        )


        self.predictor = PredictionHead(
            d_model=self.d_model,
            patch_num=self.patch_num,
            pred_len=self.pred_len,
            dropout=configs.dropout
        )


        self.dropout = nn.Dropout(configs.dropout)


        self.time_after_cgi = TimeFFN(self.d_model, configs.dropout)
        self.freq_after_cgi = TimeFFN(self.d_model, configs.dropout)

    def _instance_norm(self, x):
        means = x.mean(dim=1, keepdim=True)
        x = x - means
        stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x = x / stdev
        return x, means, stdev


    def _calibrate_coint_matrix(self, coint_matrix, H_freq, x_freq_raw, B, C):


        global_freq_complex = torch.fft.rfft(x_freq_raw, dim=-1)
        global_freq_real = global_freq_complex.real
        global_freq_imag = global_freq_complex.imag
        global_freq_features = torch.cat([global_freq_real, global_freq_imag], dim=-1)
        global_freq_embed = self.freq_global_proj(global_freq_features)
        global_freq_embed = self.freq_global_norm(global_freq_embed)
        global_freq_embed = self.freq_global_dropout(global_freq_embed)


        freq_proj = self.coint_scorer.W_u(H_freq)
        freq_agg = freq_proj.mean(dim=1)
        freq_agg = freq_agg.view(B, C, self.d_model)


        global_freq_bcd = global_freq_embed.view(B, C, self.d_model)
        global_context = global_freq_bcd.mean(dim=1, keepdim=True)

        freq_i = freq_agg.repeat_interleave(C, dim=1)
        freq_j = freq_agg.repeat(1, C, 1)
        global_context_expanded = global_context.expand(-1, C * C, -1)


        calibration_input = torch.cat([freq_i, freq_j, global_context_expanded], dim=-1)
        delta = self.mlp_delta(calibration_input).squeeze(-1)
        delta = delta.view(B, C, C)


        local_agg = freq_agg.mean(dim=1)
        global_agg = global_freq_bcd.mean(dim=1)

        match_input = torch.cat([local_agg, global_agg], dim=-1)
        r_match = self.mlp_eta(match_input)

        global_freq_var = global_freq_bcd.var(dim=1)
        global_freq_info = global_freq_var.mean(dim=1, keepdim=True)
        r_info = torch.sigmoid(global_freq_info * 30 - 8)

        adaptive_weight = r_match * r_info
        adaptive_weight = torch.clamp(adaptive_weight, 0.0, 0.3)
        adaptive_weight = adaptive_weight.unsqueeze(-1)


        eta_eff = self.eta_base * adaptive_weight
        coint_matrix = coint_matrix + eta_eff * delta
        coint_matrix = torch.clamp(coint_matrix, 0.0, 1.0)

        return coint_matrix

    def forward(self, x_enc):


        B, L, C = x_enc.shape


        x_time, means, stdev = self._instance_norm(x_enc)


        x_time = x_time.transpose(1, 2)
        H_time, _ = self.patch_embedding(x_time)
        H_time = self.time_processor(H_time)


        x_freq_raw = x_time.reshape(B * C, L)


        patch_freq_complex, patch_freq_magnitude = self.freq_local_embedding.get_patch_spectrum(x_freq_raw)
        drift_map = self.drift_estimation(patch_freq_magnitude)
        drift_patch = drift_map.mean(dim=-1, keepdim=True)


        credibility_mask = self.spectral_purifier(patch_freq_magnitude, drift_map)
        purified_spectrum = patch_freq_complex * credibility_mask


        H_freq = self.freq_local_embedding.embed_filtered_spectrum(purified_spectrum)


        H_time, H_freq = self.cgi(H_time, H_freq, drift_patch=drift_patch)
        H_time = self.time_after_cgi(H_time)
        H_freq = self.freq_after_cgi(H_freq)


        coint_matrix = self.coint_scorer(H_freq, B, C)

        coint_matrix = self._calibrate_coint_matrix(coint_matrix, H_freq, x_freq_raw, B, C)


        H_time = self.cvt(H_time, B, C)


        H_freq = self.scg(H_freq, coint_matrix, B, C)


        H_fused = self.tf_fusion(H_time, H_freq)


        H_fused = H_fused.view(B, C, self.patch_num, self.d_model)
        out = self.predictor(H_fused)

        out = out * stdev[:, 0, :].unsqueeze(1)
        out = out + means[:, 0, :].unsqueeze(1)

        return out
