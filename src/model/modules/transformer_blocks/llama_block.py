import torch
from torch import nn, Tensor

from src.model.modules.positional_encoders import RoPE
from src.model.modules.ffns import FFN
from src.model.modules.attention import RoPESDPA


class LLaMaBlock(nn.Module):

    def __init__(
        self,
        attention: nn.Module,
        ffn: nn.Module,
        embed_dim: int = 2048,
        dropout: float = 0.1,
        norm_eps: float = 1e-5,
    ):
        super().__init__()

        self.dropout = dropout
        self.embed_dim = embed_dim

        self.rms1 = nn.RMSNorm(self.embed_dim, eps=norm_eps)
        self.attention = attention
        self.dropout1 = nn.Dropout(p=self.dropout)

        self.rms2 = nn.RMSNorm(self.embed_dim, eps=norm_eps)
        self.ffn = ffn
        self.dropout2 = nn.Dropout(p=self.dropout)

    def forward(self, x: Tensor, attention_mask: Tensor) -> Tensor:
        x = self.dropout1(self.attention(self.rms1(x), attention_mask)) + x
        x = self.dropout2(self.ffn(self.rms2(x))) + x
        return x
