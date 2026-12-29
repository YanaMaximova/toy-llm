import torch
from torch import nn, Tensor
from torch.nn.functional import scaled_dot_product_attention

from src.model.modules.positional_encoders import RoPE


class RoPESDPA(nn.Module):
    def __init__(
        self,
        positional_embedding: RoPE,
        embed_dim: int = 2048,
        num_heads: int = 16,
        dropout: float = 0.1,
        enable_gqa: bool = False,
        num_kv_heads: int | None = None
    ) -> None:
        super().__init__()

        assert embed_dim % num_heads == 0
        assert (enable_gqa and num_kv_heads and num_heads % num_kv_heads == 0) or (not enable_gqa and num_kv_heads is None)

        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.dropout = dropout
        self.enable_gqa = enable_gqa
        self.num_kv_heads = num_kv_heads if self.enable_gqa else num_heads
        self.kv_dim = self.num_kv_heads * self.head_dim

        self.qkv = nn.Linear(embed_dim, embed_dim + 2 * self.kv_dim, bias=False)
        self.rope = positional_embedding

        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)


    def forward(self, x: Tensor, attn_mask: Tensor) -> Tensor:
        batch_size, seq_len, embed_dim = x.shape

        qkv = self.qkv(x)
        q, k, v = torch.split(qkv, [embed_dim, self.kv_dim, self.kv_dim], dim=-1)

        q = q.view(batch_size, seq_len, self.num_heads, -1).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_kv_heads, -1).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_kv_heads, -1).transpose(1, 2)

        q, k = self.rope(q, k)
        x = scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            enable_gqa=self.enable_gqa
        )
        x = x.transpose(1, 2).reshape(batch_size, seq_len, -1)
        return self.out_proj(x)
