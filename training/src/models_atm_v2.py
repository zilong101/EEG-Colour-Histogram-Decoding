"""EEG modules adapted from ATM-E. See third_party/ATM-LICENSE.txt and RIGHTS.md."""

import torch
import torch.nn as nn
import math
from einops.layers.torch import Rearrange


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model + 1, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term[: d_model // 2 + 1])
        pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])
        self.register_buffer("pe", pe)

    def forward(self, x):
        pe = self.pe[: x.size(0), :].unsqueeze(1).repeat(1, x.size(1), 1)
        x = x + pe
        return x


class EEGAttention(nn.Module):
    def __init__(self, channel, d_model, nhead):
        super().__init__()
        self.pos_encoder = PositionalEncoding(d_model)
        self.encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead)
        self.transformer_encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=1)

    def forward(self, src):

        src = src.permute(2, 0, 1)
        src = self.pos_encoder(src)
        output = self.transformer_encoder(src)
        return output.permute(1, 2, 0)


class PatchEmbedding(nn.Module):
    def __init__(self, emb_size=40, input_channels=63):
        super().__init__()
        self.tsconv = nn.Sequential(
            nn.Conv2d(1, 40, (1, 25), (1, 1)),
            nn.AvgPool2d((1, 51), (1, 5)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Conv2d(40, 40, (input_channels, 1), (1, 1)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Dropout(0.5),
        )
        self.projection = nn.Sequential(
            nn.Conv2d(40, emb_size, (1, 1), stride=(1, 1)),
            Rearrange("b e (h) (w) -> b (h w) e"),
        )

    def forward(self, x):
        x = self.tsconv(x)
        x = self.projection(x)
        return x


class Enc_eeg_ATM(nn.Module):
    def __init__(self, emb_size=40, input_channels=63, input_time=250):
        super().__init__()
        self.attention = EEGAttention(channel=input_channels, d_model=input_channels, nhead=1)
        self.patch_embed = PatchEmbedding(emb_size, input_channels)
        self.flatten = nn.Flatten()

    def forward(self, x):
        x = x.squeeze(1)
        x = self.attention(x)
        x = x.unsqueeze(1)
        x = self.patch_embed(x)
        x = self.flatten(x)
        return x


class Proj_eeg(nn.Sequential):
    def __init__(self, embedding_dim=1440, proj_dim=768, drop_proj=0.5):
        super().__init__(
            nn.Linear(embedding_dim, proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
            nn.Dropout(drop_proj),
            nn.LayerNorm(proj_dim),
        )


class FeatureAttention(nn.Module):
    """
    Two learned gates for the first 256 and remaining coordinates.
    """

    def __init__(self, input_dim=512):
        super().__init__()

        self.attn_net = nn.Sequential(
            nn.Linear(input_dim, 64), nn.Tanh(), nn.Linear(64, 2), nn.Softmax(dim=1)
        )

    def forward(self, x):

        scores = self.attn_net(x)

        w_obj = scores[:, 0].unsqueeze(1)
        w_bg = scores[:, 1].unsqueeze(1)

        x_obj = x[:, :256]
        x_bg = x[:, 256:]

        x_obj_weighted = x_obj * (1 + w_obj)
        x_bg_weighted = x_bg * (1 + w_bg)

        return torch.cat([x_obj_weighted, x_bg_weighted], dim=1)


class ColorEncoder_Attn(nn.Module):

    def __init__(self, input_dim=512, hidden_dim=1024, out_dim=768, dropout=0.3):
        super().__init__()

        self.feature_attn = FeatureAttention(input_dim)

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )
        self.final_norm = nn.LayerNorm(out_dim)

    def forward(self, x):

        x = self.feature_attn(x)

        x = self.mlp(x)
        x = self.final_norm(x)
        return x
