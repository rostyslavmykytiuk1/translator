"""Transformer encoder-decoder (PLAN.md section 4.3), laid out so every weight maps directly
onto CTranslate2's TransformerSpec: pre-norm with a final layer norm, ReLU, sinusoidal
positions, embeddings scaled by sqrt(width), one embedding matrix shared by the encoder,
the decoder and the output layer, fused query/key/value weights."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

LN_EPS = 1e-5


def sinusoids(n_positions: int, dim: int) -> torch.Tensor:
    """Position table [n, dim]: sines in the first half, cosines in the second, as in
    tensor2tensor and OpenNMT; it is written into the exported model, so it must not change."""
    half = dim // 2
    steps = torch.arange(half, dtype=torch.float64) / max(half - 1, 1)
    freq = torch.exp(-math.log(10000.0) * steps)
    angles = torch.arange(n_positions, dtype=torch.float64)[:, None] * freq[None, :]
    return torch.cat([angles.sin(), angles.cos()], dim=1).float()


class Attention(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float, cross: bool):
        super().__init__()
        self.heads, self.dropout, self.cross = heads, dropout, cross
        self.norm = nn.LayerNorm(d, eps=LN_EPS)
        if cross:
            self.q = nn.Linear(d, d)
            self.kv = nn.Linear(d, 2 * d)  # keys then values
        else:
            self.qkv = nn.Linear(d, 3 * d)  # queries, keys, values
        self.out = nn.Linear(d, d)

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        return x.view(b, t, self.heads, d // self.heads).transpose(1, 2)

    def forward(self, x, memory=None, mask=None, causal=False):
        h = self.norm(x)
        if self.cross:
            q = self.q(h)
            k, v = self.kv(memory).chunk(2, dim=-1)
        else:
            q, k, v = self.qkv(h).chunk(3, dim=-1)
        out = F.scaled_dot_product_attention(
            self._heads(q), self._heads(k), self._heads(v), attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0, is_causal=causal)
        b, _, t, _ = out.shape
        return self.out(out.transpose(1, 2).reshape(b, t, -1))


class FeedForward(nn.Module):
    def __init__(self, d: int, ff: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(d, eps=LN_EPS)
        self.linear_0, self.linear_1 = nn.Linear(d, ff), nn.Linear(ff, d)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.linear_1(self.dropout(F.relu(self.linear_0(self.norm(x)))))


class EncoderLayer(nn.Module):
    def __init__(self, d, ff, heads, dropout):
        super().__init__()
        self.self_attn = Attention(d, heads, dropout, cross=False)
        self.ffn = FeedForward(d, ff, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        x = x + self.dropout(self.self_attn(x, mask=mask))
        return x + self.dropout(self.ffn(x))


class DecoderLayer(nn.Module):
    def __init__(self, d, ff, heads, dropout):
        super().__init__()
        self.self_attn = Attention(d, heads, dropout, cross=False)
        self.cross_attn = Attention(d, heads, dropout, cross=True)
        self.ffn = FeedForward(d, ff, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, memory, memory_mask):
        x = x + self.dropout(self.self_attn(x, causal=True))
        x = x + self.dropout(self.cross_attn(x, memory=memory, mask=memory_mask))
        return x + self.dropout(self.ffn(x))


class Transformer(nn.Module):
    def __init__(self, vocab_size: int, enc_layers: int, dec_layers: int, d_model: int,
                 ff: int, heads: int, dropout: float, max_positions: int = 1024,
                 pad_id: int = 0):
        super().__init__()
        self.pad_id, self.d_model = pad_id, d_model
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.register_buffer("positions", sinusoids(max_positions, d_model), persistent=False)
        self.encoder = nn.ModuleList(EncoderLayer(d_model, ff, heads, dropout)
                                     for _ in range(enc_layers))
        self.decoder = nn.ModuleList(DecoderLayer(d_model, ff, heads, dropout)
                                     for _ in range(dec_layers))
        self.enc_norm = nn.LayerNorm(d_model, eps=LN_EPS)
        self.dec_norm = nn.LayerNorm(d_model, eps=LN_EPS)
        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for name, p in self.named_parameters():
            if name == "embed.weight":
                nn.init.normal_(p, 0.0, self.d_model ** -0.5)
                with torch.no_grad():
                    p[self.pad_id].zero_()
            elif p.dim() > 1:
                nn.init.xavier_uniform_(p)
            elif name.endswith("bias"):
                nn.init.zeros_(p)

    def _embed(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.embed(tokens) * math.sqrt(self.d_model)
        return self.dropout(x + self.positions[: tokens.shape[1]])

    def encode(self, src: torch.Tensor):
        """src [batch, s] -> memory [batch, s, d] and the key mask [batch, 1, 1, s]."""
        mask = (src != self.pad_id)[:, None, None, :]
        x = self._embed(src)
        for layer in self.encoder:
            x = layer(x, mask)
        return self.enc_norm(x), mask

    def decode(self, tgt_in: torch.Tensor, memory, memory_mask,
               last_only: bool = False) -> torch.Tensor:
        """Logits [batch, t, vocab] for every target position (or only the last one)."""
        x = self._embed(tgt_in)
        for layer in self.decoder:
            x = layer(x, memory, memory_mask)
        if last_only:
            x = x[:, -1:]
        return F.linear(self.dec_norm(x), self.embed.weight)

    def forward(self, src, tgt_in):
        memory, mask = self.encode(src)
        return self.decode(tgt_in, memory, mask)

    @torch.no_grad()
    def greedy(self, src: torch.Tensor, bos_id: int, eos_id: int, max_len: int) -> list[list[int]]:
        """Greedy decoding without a cache (for development scores and export checks)."""
        max_len = min(max_len, self.positions.shape[0] - 1)  # stay inside the position table
        memory, mask = self.encode(src)
        ys = torch.full((src.shape[0], 1), bos_id, dtype=torch.long, device=src.device)
        done = torch.zeros(src.shape[0], dtype=torch.bool, device=src.device)
        for _ in range(max_len):
            nxt = self.decode(ys, memory, mask, last_only=True)[:, -1].argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, self.pad_id), nxt)
            ys = torch.cat([ys, nxt[:, None]], dim=1)
            done |= nxt == eos_id
            if done.all():
                break
        out = []
        for row in ys[:, 1:].tolist():
            out.append(row[: row.index(eos_id)] if eos_id in row else
                       [t for t in row if t != self.pad_id])
        return out


def build_model(vocab_size: int, dims: dict, max_positions: int = 1024) -> Transformer:
    return Transformer(vocab_size, dims["enc_layers"], dims["dec_layers"], dims["d_model"],
                       dims["ff"], dims["heads"], dims["dropout"], max_positions)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
