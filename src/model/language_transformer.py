from copy import deepcopy

import torch
from torch import nn, Tensor

from src.model.modules.transformer_blocks import LLaMaBlock


class LanguageTransformer(nn.Module):
    def __init__(
        self,
        transformer_block: nn.Module,
        n_blocks: int = 8,
        embed_dim: int = 2048,
        vocab_size: int = 30_000,
    ):
        super().__init__()
        self.n_blocks = n_blocks
        self.embed_dim = embed_dim
        self.vocab_size = vocab_size

        self.embedding = nn.Embedding(self.vocab_size, self.embed_dim)
        self.transformer_blocks = nn.ModuleList([deepcopy(transformer_block) for _ in range(self.n_blocks)])
        self.final_rmsnorm = nn.RMSNorm(self.embed_dim)

    def forward(self, batch) -> Tensor:
        x, attention_mask = batch["input_ids"], batch["attention_mask"]
        x = self.embedding(x)
        for block in self.transformer_blocks:
            x = block(x, attention_mask)
        x = self.final_rmsnorm(x)
        logits = nn.functional.linear(x, self.embedding.weight, bias=None)

        return logits
