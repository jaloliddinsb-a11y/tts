"""Compact flow-matching text-to-mel model for multivoice-flow.

Requires the ``train`` extra (torch). This is the runnable training
skeleton, not the Phase 1 adapted base (ADR 0010); it makes no quality
claims. Concrete choices where the docs leave room:

- Length handling uses ZipVoice-style filler tokens: the encoded
  phoneme sequence occupies the first frames and a learned filler
  embedding fills the rest, so no forced-alignment duration labels are
  needed. The explicit duration predictor of ADR 0002
  (``FlowConfig.duration_predictor``) belongs to the adapted Phase 1
  base; this skeleton rejects ``duration_predictor=True``.
- DiT blocks use adaptive LayerNorm conditioned on the flow time step
  with a single shared modulation network plus per-block learned
  offsets (adaLN-single, PixArt-style) to keep the compact preset small.
- The phoneme encoder is a small pre-norm transformer over token
  embeddings; the ``text_encoder`` config name describes the Phase 1
  design, not this skeleton.
- The acoustic DiT adds fixed sinusoidal absolute frame positions to the
  input projection. Without them every filler frame (all frames past
  the phoneme prefix) is identical up to the noisy mel, so the velocity
  field would be permutation-equivariant over the filler region and
  could not tell early from late frames. Absolute sinusoids were chosen
  over RoPE because they are parameter-free, mirror the text encoder,
  keep padding invariance (positions count from the first frame and
  padded keys are masked), and need no change to the attention blocks.
- Speaker conditioning accepts an optional global speaker embedding;
  the speaker prompt encoder is out of scope for the skeleton.
"""

import math
from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from multivoice_models.errors import ConfigError, DataError
from multivoice_models.flow.config import FlowConfig


def _sinusoidal_embedding(values: Tensor, dim: int) -> Tensor:
    """Return sinusoidal features of shape (N, dim) for values of shape (N,)."""
    half = dim // 2
    exponent = -math.log(10000.0) * torch.arange(half, device=values.device, dtype=torch.float32)
    exponent = exponent / half
    freqs = torch.exp(exponent)
    args = values[:, None] * freqs[None, :]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class _SelfAttention(nn.Module):
    """Multi-head self-attention with a key padding mask (True = valid)."""

    def __init__(self, hidden: int, heads: int) -> None:
        """Create qkv/output projections for the given width and head count."""
        super().__init__()
        self.heads = heads
        self.head_dim = hidden // heads
        self.hidden = hidden
        self.qkv = nn.Linear(hidden, 3 * hidden)
        self.out = nn.Linear(hidden, hidden)

    def forward(self, x: Tensor, key_mask: Tensor) -> Tensor:
        """Attend over valid keys; x is (B, T, H), key_mask is (B, T)."""
        b, t, _ = x.shape
        qkv = cast(Tensor, self.qkv(x)).reshape(b, t, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        mask = key_mask[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = out.transpose(1, 2).reshape(b, t, self.hidden)
        return cast(Tensor, self.out(out))


class _TransformerBlock(nn.Module):
    """Pre-norm transformer block used by the phoneme encoder."""

    def __init__(self, hidden: int, heads: int, ffn_mult: int) -> None:
        """Create attention and feed-forward sublayers."""
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden)
        self.attn = _SelfAttention(hidden, heads)
        self.norm2 = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(
            nn.Linear(hidden, ffn_mult * hidden),
            nn.GELU(),
            nn.Linear(ffn_mult * hidden, hidden),
        )

    def forward(self, x: Tensor, key_mask: Tensor) -> Tensor:
        """Apply masked attention and feed-forward with residual links."""
        x = x + cast(Tensor, self.attn(cast(Tensor, self.norm1(x)), key_mask))
        return x + cast(Tensor, self.ffn(cast(Tensor, self.norm2(x))))


class _DiTBlock(nn.Module):
    """DiT block with adaLN-single modulation (shared base + learned offsets)."""

    def __init__(self, hidden: int, heads: int, ffn_mult: int) -> None:
        """Create zero-offset modulation, attention, and feed-forward sublayers."""
        super().__init__()
        self.modulation = nn.Parameter(torch.zeros(6, hidden))
        self.norm1 = nn.LayerNorm(hidden, elementwise_affine=False)
        self.attn = _SelfAttention(hidden, heads)
        self.norm2 = nn.LayerNorm(hidden, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(hidden, ffn_mult * hidden),
            nn.GELU(),
            nn.Linear(ffn_mult * hidden, hidden),
        )

    def forward(self, x: Tensor, mod: Tensor, key_mask: Tensor) -> Tensor:
        """Modulate, attend, and transform; mod is (B, 6, H)."""
        shifts = (mod + self.modulation).unbind(1)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = shifts
        h = cast(Tensor, self.norm1(x)) * (1.0 + scale_msa[:, None, :]) + shift_msa[:, None, :]
        x = x + gate_msa[:, None, :] * cast(Tensor, self.attn(h, key_mask))
        h = cast(Tensor, self.norm2(x)) * (1.0 + scale_mlp[:, None, :]) + shift_mlp[:, None, :]
        return x + gate_mlp[:, None, :] * cast(Tensor, self.ffn(h))


class _Modulation(nn.Module):
    """Zero-initialized adaLN projection of the conditioning vector."""

    def __init__(self, hidden: int, chunks: int) -> None:
        """Create a SiLU + linear projection into ``chunks * hidden`` features."""
        super().__init__()
        self.linear = nn.Linear(hidden, chunks * hidden)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, c: Tensor) -> Tensor:
        """Project the conditioning vector (B, H) to (B, chunks * H)."""
        return cast(Tensor, self.linear(F.silu(c)))


class TextEncoder(nn.Module):
    """Token-embedding phoneme encoder with a learned language embedding."""

    def __init__(
        self,
        vocab_size: int,
        hidden: int,
        layers: int,
        heads: int,
        ffn_mult: int,
    ) -> None:
        """Create the embedding table and transformer stack.

        Args:
            vocab_size: Number of phoneme/special tokens.
            hidden: Embedding and transformer width.
            layers: Transformer depth.
            heads: Attention heads per layer.
            ffn_mult: Feed-forward expansion factor.
        """
        super().__init__()
        self.hidden = hidden
        self.embedding = nn.Embedding(vocab_size, hidden)
        self.language_embedding = nn.Parameter(torch.zeros(hidden))
        blocks = [_TransformerBlock(hidden, heads, ffn_mult) for _ in range(layers)]
        self.blocks = nn.ModuleList(blocks)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, tokens: Tensor, lengths: Tensor) -> Tensor:
        """Encode token ids (B, L) with valid lengths (B,) to (B, L, H)."""
        _, length = tokens.shape
        positions = torch.arange(length, device=tokens.device, dtype=torch.float32)
        x = cast(Tensor, self.embedding(tokens)) + self.language_embedding
        x = x + _sinusoidal_embedding(positions, self.hidden)[None, :, :]
        key_mask = torch.arange(length, device=tokens.device)[None, :] < lengths[:, None]
        # A fully masked softmax row produces NaNs; dropped conditions keep one
        # key valid. Their outputs are discarded by the filler expansion.
        key_mask[:, 0] = True
        for block in self.blocks:
            x = cast(Tensor, block(x, key_mask))
        return cast(Tensor, self.norm(x))


class FlowModel(nn.Module):
    """Flow-matching DiT over log-mel frames, conditioned on phonemes and time.

    The velocity field takes noisy mel ``x_t``, flow time ``t`` in [0, 1],
    phoneme tokens, and an optional global speaker embedding. Text is
    expanded to the mel length with filler tokens (see the module docstring).
    """

    def __init__(self, config: FlowConfig, vocab_size: int) -> None:
        """Build the model from a flow config and vocabulary size.

        Args:
            config: Model hyperparameters; ``duration_predictor`` must be False.
            vocab_size: Number of tokens the text encoder embeds.

        Raises:
            ConfigError: If the config requests unsupported features.
        """
        super().__init__()
        if config.duration_predictor:
            raise ConfigError(
                "the skeleton uses filler-token length handling; set duration_predictor=False "
                "(explicit durations need alignment labels and arrive with the Phase 1 base)"
            )
        if vocab_size <= 0:
            raise ConfigError("vocab_size must be positive")
        self.config = config
        self.hidden = config.dit_hidden
        self.mel_bins = config.mel_bins
        hidden = config.dit_hidden
        self.text_encoder = TextEncoder(
            vocab_size,
            hidden,
            config.text_layers,
            config.dit_heads,
            config.ffn_mult,
        )
        self.filler = nn.Parameter(torch.zeros(hidden))
        self.in_proj = nn.Linear(config.mel_bins + hidden, hidden)
        self.time_mlp = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.speaker_proj = nn.Linear(hidden, hidden)
        self.adaln = _Modulation(hidden, 6)
        dit_blocks = [
            _DiTBlock(hidden, config.dit_heads, config.ffn_mult) for _ in range(config.dit_layers)
        ]
        self.blocks = nn.ModuleList(dit_blocks)
        self.final_norm = nn.LayerNorm(hidden, elementwise_affine=False)
        self.final_mod = _Modulation(hidden, 2)
        self.out_proj = nn.Linear(hidden, config.mel_bins)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def num_parameters(self) -> int:
        """Return the total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters())

    def _expand_text(
        self,
        text: Tensor,
        lengths: Tensor,
        frame_lengths: Tensor,
        n_frames: int,
    ) -> Tensor:
        """Place encoded phonemes in the first frames; fill the rest with filler.

        Raises:
            DataError: If any example has more phonemes than valid mel frames.
        """
        if bool((lengths > frame_lengths.clamp(max=n_frames)).any()):
            raise DataError("phoneme sequence is longer than the mel; cannot expand with filler")
        # Valid tokens fit in n_frames (checked above), so only padding is trimmed.
        text = text[:, :n_frames]
        padded = F.pad(text, (0, 0, 0, n_frames - text.shape[1]))
        positions = torch.arange(n_frames, device=text.device)[None, :, None]
        mask = positions < lengths[:, None, None]
        return torch.where(mask, padded, self.filler)

    def forward(
        self,
        x_t: Tensor,
        t: Tensor,
        tokens: Tensor,
        token_lengths: Tensor,
        frame_lengths: Tensor,
        speaker: Tensor | None = None,
    ) -> Tensor:
        """Predict the flow velocity at (x_t, t).

        Args:
            x_t: Noisy mel of shape (B, T, mel_bins).
            t: Flow time in [0, 1], shape (B,).
            tokens: Phoneme token ids, shape (B, L).
            token_lengths: Valid token counts, shape (B,); zero drops the text.
            frame_lengths: Valid mel frame counts, shape (B,); every
                ``token_lengths[i]`` must be at most ``frame_lengths[i]``.
            speaker: Optional global speaker embedding, shape (B, hidden).

        Returns:
            Velocity prediction of shape (B, T, mel_bins).

        Raises:
            DataError: If an example has more phonemes than valid frames.
        """
        _, n_frames, _ = x_t.shape
        text = self.text_encoder(tokens, token_lengths)
        cond = self._expand_text(text, token_lengths, frame_lengths, n_frames)
        h = cast(Tensor, self.in_proj(torch.cat([x_t, cond], dim=-1)))
        frame_positions = torch.arange(n_frames, device=x_t.device, dtype=torch.float32)
        h = h + _sinusoidal_embedding(frame_positions, self.hidden).to(h.dtype)[None, :, :]
        c = cast(Tensor, self.time_mlp(_sinusoidal_embedding(t * 1000.0, self.hidden)))
        if speaker is not None:
            c = c + cast(Tensor, self.speaker_proj(speaker))
        mod = cast(Tensor, self.adaln(c)).reshape(-1, 6, self.hidden)
        key_mask = torch.arange(n_frames, device=x_t.device)[None, :] < frame_lengths[:, None]
        for block in self.blocks:
            h = cast(Tensor, block(h, mod, key_mask))
        shift, scale = self.final_mod(c).chunk(2, dim=-1)
        h = self.final_norm(h) * (1.0 + scale[:, None, :]) + shift[:, None, :]
        return cast(Tensor, self.out_proj(h))
