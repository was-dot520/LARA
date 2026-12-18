
import torch
import torch.nn as nn
from torch.nn import functional as F


class LaraModel(nn.Module):
    def __init__(
        self,
        vocab_size=8000,
        d_model=256,
        n_heads=8,
        n_layers=6,
        max_seq_len=256
    ):
        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size, d_model
        )

        self.position_embedding = nn.Embedding(
            max_seq_len, d_model
        )

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=1024,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=n_layers
        )

        self.output = nn.Linear(
            d_model, vocab_size
        )

    def forward(self, x):
        batch_size, seq_len = x.shape

        positions = torch.arange(
            seq_len, device=x.device
        )

        x = self.token_embedding(x)
        x = x + self.position_embedding(positions)

        mask = torch.triu(
            torch.ones(
                seq_len, seq_len,
                device=x.device
            ),
            diagonal=1
        ).bool()

        x = self.transformer(
            x,
            mask=mask,
            is_causal=True
        )

        return self.output(x)
