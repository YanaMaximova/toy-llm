import torch
from torch import nn


class FFN(nn.Module):
    def __init__(
        self,
        activation: nn.Module,
        embed_dim: int = 2048,
        inner_dim: int = 4096,
        dropout: float = 0.1,

    ) -> None:
        super().__init__()

        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, inner_dim, bias=False),
            activation,
            nn.Dropout(dropout),
            nn.Linear(inner_dim, embed_dim, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ffn(x)