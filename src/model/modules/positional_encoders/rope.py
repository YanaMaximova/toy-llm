import torch
from torch import nn


class RoPE(nn.Module):
    def __init__(
        self,
        frequency: int = 10_000,
        d_head: int = 2048,
        max_seq_len: int = 8192,
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__()

        self.frequency = frequency
        self.d_head = d_head

        positions = torch.arange(max_seq_len, device=device)
        coords = torch.arange(d_head // 2, device=device)
        freqs = torch.pow(
            self.frequency,
            -2 * coords.repeat_interleave(2) / d_head,
        )
        freqs_with_pos = torch.outer(positions, freqs)
        self.register_buffer("cos", freqs_with_pos.cos(), persistent=False)
        self.register_buffer("sin", freqs_with_pos.sin(), persistent=False)

    def _rotate(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack((-x[..., 1::2], x[..., ::2]), dim=-1).flatten(-2)

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_shape, k_shape = queries.shape, keys.shape

        # [batch_size, num_heads, seq_len, head_dim]
        assert len(q_shape) == len(k_shape) == 4
        # all dims must be equal except for heads (GQA)
        assert q_shape[0] == k_shape[0] and q_shape[2] == k_shape[2] and q_shape[3] == k_shape[3]
        seq_len = q_shape[2]

        q_new = queries * self.cos[:seq_len, :] + self._rotate(queries) * self.sin[:seq_len, :]
        k_new = keys * self.cos[:seq_len, :] + self._rotate(keys) * self.sin[:seq_len, :]

        return q_new.to(queries.dtype), k_new.to(keys.dtype)
