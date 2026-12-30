"""Standalone Qwen3-TTS 12Hz audio decoder (codec codes -> 24 kHz waveform).

Loads only the `decoder.*` tensors from `speech_tokenizer/model.safetensors`,
skipping the unused Mimi encoder and avoiding external audio/librosa/qwen_tts
dependencies. Supports full and chunked/streaming decode with left context.
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
import time
import wave

import numpy as np
from safetensors import safe_open
import torch
from torch import nn
from torch.nn import functional as F


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * y.to(dtype)


class _LayerScale(nn.Module):
    def __init__(self, dim: int, init_scale: float = 0.01):
        super().__init__()
        self.scale = nn.Parameter(torch.full((dim,), init_scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * x


class _CausalConv1d(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int,
        dilation: int = 1,
        stride: int = 1,
        groups: int = 1,
    ):
        super().__init__()
        self.conv = nn.Conv1d(
            in_ch, out_ch, kernel_size, stride=stride, dilation=dilation, groups=groups
        )
        self.stride = stride
        self.eff_kernel = (kernel_size - 1) * dilation + 1
        self.padding = self.eff_kernel - stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length = x.shape[-1]
        n_frames = (length - self.eff_kernel + self.padding) / self.stride + 1
        ideal = (math.ceil(n_frames) - 1) * self.stride + (self.eff_kernel - self.padding)
        extra_pad = ideal - length
        x = F.pad(x, (self.padding, extra_pad), mode="constant", value=0.0)
        return self.conv(x).contiguous()


class _CausalTransConv1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, stride: int = 1):
        super().__init__()
        self.conv = nn.ConvTranspose1d(in_ch, out_ch, kernel_size, stride=stride)
        self.right_pad = int(kernel_size - stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)
        if self.right_pad > 0:
            y = y[..., : y.shape[-1] - self.right_pad]
        return y.contiguous()


class _ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dwconv = _CausalConv1d(dim, dim, kernel_size=7, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(1e-6 * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.dwconv(x).permute(0, 2, 1)
        h = self.norm(h)
        h = self.pwconv2(F.gelu(self.pwconv1(h)))
        h = (self.gamma * h).permute(0, 2, 1)
        return residual + h


class _SnakeBeta(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = torch.exp(self.alpha).view(1, -1, 1)
        b = torch.exp(self.beta).view(1, -1, 1)
        return x + (1.0 / (b + 1e-9)) * torch.sin(x * a).pow(2)


class _ResidualUnit(nn.Module):
    def __init__(self, dim: int, dilation: int):
        super().__init__()
        self.act1 = _SnakeBeta(dim)
        self.conv1 = _CausalConv1d(dim, dim, kernel_size=7, dilation=dilation)
        self.act2 = _SnakeBeta(dim)
        self.conv2 = _CausalConv1d(dim, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv2(self.act2(self.conv1(self.act1(x))))
        return x + h


class _DecoderBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, upsample_rate: int):
        super().__init__()
        blocks = [
            _SnakeBeta(in_dim),
            _CausalTransConv1d(in_dim, out_dim, 2 * upsample_rate, upsample_rate),
        ]
        for dilation in (1, 3, 9):
            blocks.append(_ResidualUnit(out_dim, dilation))
        self.block = nn.ModuleList(blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for mod in self.block:
            x = mod(x)
        return x


class _SlidingAttention(nn.Module):
    def __init__(self, hidden: int, heads: int, kv_heads: int, head_dim: int, sliding_window: int):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.sliding_window = sliding_window
        self.scaling = head_dim**-0.5
        self.q_proj = nn.Linear(hidden, heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(heads * head_dim, hidden, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        q = self.q_proj(x).view(bsz, seqlen, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seqlen, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seqlen, self.kv_heads, self.head_dim).transpose(1, 2)
        q = (q * cos) + (_rotate_half(q) * sin)
        k = (k * cos) + (_rotate_half(k) * sin)
        if self.kv_heads != self.heads:
            rep = self.heads // self.kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=self.scaling)
        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, self.heads * self.head_dim)
        return self.o_proj(out)


class _TransformerLayer(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        h = cfg["hidden_size"]
        inter = cfg["intermediate_size"]
        eps = cfg["rms_norm_eps"]
        init_scale = cfg.get("layer_scale_initial_scale", 0.01)
        self.input_layernorm = _RMSNorm(h, eps)
        self.self_attn = _SlidingAttention(
            h,
            cfg["num_attention_heads"],
            cfg["num_key_value_heads"],
            cfg["head_dim"],
            cfg["sliding_window"],
        )
        self.self_attn_layer_scale = _LayerScale(h, init_scale)
        self.post_attention_layernorm = _RMSNorm(h, eps)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(h, inter, bias=False)
        self.mlp.up_proj = nn.Linear(h, inter, bias=False)
        self.mlp.down_proj = nn.Linear(inter, h, bias=False)
        self.mlp_layer_scale = _LayerScale(h, init_scale)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.self_attn_layer_scale(
            self.self_attn(self.input_layernorm(x), cos, sin, attn_mask)
        )
        h = self.post_attention_layernorm(x)
        h = self.mlp.down_proj(F.silu(self.mlp.gate_proj(h)) * self.mlp.up_proj(h))
        return x + self.mlp_layer_scale(h)


class _PreTransformer(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.head_dim = cfg["head_dim"]
        self.rope_theta = float(cfg.get("rope_theta", 10000.0))
        self.sliding_window = int(cfg["sliding_window"])
        self.input_proj = nn.Linear(cfg["latent_dim"], cfg["hidden_size"])
        self.layers = nn.ModuleList(
            [_TransformerLayer(cfg) for _ in range(cfg["num_hidden_layers"])]
        )
        self.norm = _RMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"])
        self.output_proj = nn.Linear(cfg["hidden_size"], cfg["latent_dim"])
        inv_freq = 1.0 / (
            self.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        seqlen = h.shape[1]
        device = h.device
        pos = torch.arange(seqlen, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(h.dtype).view(1, 1, seqlen, self.head_dim)
        sin = emb.sin().to(h.dtype).view(1, 1, seqlen, self.head_dim)

        # Causal sliding-window mask: j <= i and i - j < sliding_window
        idx = torch.arange(seqlen, device=device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
        allowed = (diff >= 0) & (diff < self.sliding_window)
        attn_mask = torch.zeros((1, 1, seqlen, seqlen), device=device, dtype=h.dtype)
        attn_mask.masked_fill_(~allowed.view(1, 1, seqlen, seqlen), torch.finfo(h.dtype).min)

        for layer in self.layers:
            h = layer(h, cos, sin, attn_mask)
        return self.output_proj(self.norm(h))


class _EuclideanCodebook(nn.Module):
    def __init__(self, dim: int, codebook_size: int):
        super().__init__()
        self.cluster_usage = nn.Parameter(torch.ones(codebook_size))
        self.embedding_sum = nn.Parameter(torch.zeros(codebook_size, dim))
        self._cached_table: torch.Tensor | None = None

    def precompute(self) -> None:
        self._cached_table = self.embedding_sum / self.cluster_usage.clamp(min=1e-5)[:, None]

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        table = (
            self._cached_table
            if self._cached_table is not None
            else self.embedding_sum / self.cluster_usage.clamp(min=1e-5)[:, None]
        )
        return F.embedding(codes, table)


class _RVQ(nn.Module):
    def __init__(self, dim: int, out_dim: int, bins: int, n_q: int):
        super().__init__()
        self.output_proj = nn.Conv1d(dim, out_dim, 1, bias=False)
        self.vq = nn.Module()
        layers = []
        for _ in range(n_q):
            m = nn.Module()
            m._codebook = _EuclideanCodebook(dim, bins)
            layers.append(m)
        self.vq.layers = nn.ModuleList(layers)

    def precompute(self) -> None:
        for layer in self.vq.layers:
            layer._codebook.precompute()

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        # codes: [B, K, T] -> iterate K
        acc = None
        for idx, layer in enumerate(self.vq.layers):
            q = layer._codebook.decode(codes[:, idx, :]).transpose(1, 2)
            acc = q if acc is None else (acc + q)
        return self.output_proj(acc)


class _SplitRVQ(nn.Module):
    def __init__(self, dim: int, out_dim: int, bins: int, n_q: int, n_q_semantic: int = 1):
        super().__init__()
        self.n_q_semantic = n_q_semantic
        self.rvq_first = _RVQ(dim, out_dim, bins, n_q_semantic)
        self.rvq_rest = _RVQ(dim, out_dim, bins, n_q - n_q_semantic)

    def precompute(self) -> None:
        self.rvq_first.precompute()
        self.rvq_rest.precompute()

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        q = self.rvq_first.decode(codes[:, : self.n_q_semantic, :])
        if codes.shape[1] > self.n_q_semantic:
            q = q + self.rvq_rest.decode(codes[:, self.n_q_semantic :, :])
        return q


class Qwen3TtsVocoder12Hz(nn.Module):
    """Self-contained Qwen3-TTS 12Hz neural vocoder (16 codebooks -> 24 kHz audio)."""

    def __init__(self, config: dict):
        super().__init__()
        dec = config["decoder_config"]
        self.sample_rate = int(config.get("output_sample_rate", 24000))
        self.num_quantizers = int(dec["num_quantizers"])
        self.upsample_rates = list(dec["upsample_rates"])
        self.upsampling_ratios = list(dec["upsampling_ratios"])
        total = 1
        for r in self.upsample_rates + self.upsampling_ratios:
            total *= int(r)
        self.samples_per_frame = total  # 1920 samples @ 24 kHz = 80 ms / frame

        self.quantizer = _SplitRVQ(
            dim=dec["codebook_dim"] // 2,
            out_dim=dec["codebook_dim"],
            bins=dec["codebook_size"],
            n_q=dec["num_quantizers"],
            n_q_semantic=dec.get("num_semantic_quantizers", 1),
        )
        self.pre_conv = _CausalConv1d(dec["codebook_dim"], dec["latent_dim"], kernel_size=3)
        self.pre_transformer = _PreTransformer(dec)

        upsample = []
        for factor in self.upsampling_ratios:
            upsample.append(
                nn.ModuleList(
                    [
                        _CausalTransConv1d(dec["latent_dim"], dec["latent_dim"], factor, factor),
                        _ConvNeXtBlock(dec["latent_dim"]),
                    ]
                )
            )
        self.upsample = nn.ModuleList(upsample)

        dec_dim = int(dec["decoder_dim"])
        blocks: list[nn.Module] = [_CausalConv1d(dec["latent_dim"], dec_dim, 7)]
        for i, rate in enumerate(self.upsample_rates):
            in_d = dec_dim // (2**i)
            out_d = dec_dim // (2 ** (i + 1))
            blocks.append(_DecoderBlock(in_d, out_d, rate))
        out_dim = dec_dim // (2 ** len(self.upsample_rates))
        blocks.append(_SnakeBeta(out_dim))
        blocks.append(_CausalConv1d(out_dim, 1, 7))
        self.decoder = nn.ModuleList(blocks)

    @classmethod
    def from_pretrained(
        cls,
        tokenizer_dir: str | Path,
        device: str = "cuda",
        dtype: torch.dtype = torch.float32,
    ) -> "Qwen3TtsVocoder12Hz":
        tdir = Path(tokenizer_dir)
        cfg = json.loads((tdir / "config.json").read_text(encoding="utf-8"))
        model = cls(cfg)
        state = {}
        with safe_open(str(tdir / "model.safetensors"), framework="pt", device="cpu") as f:
            for key in f.keys():
                if not key.startswith("decoder."):
                    continue
                if ".input_proj." in key and key.startswith("decoder.quantizer."):
                    continue  # Encoder-only quantizer projection, unused during decode
                state[key[len("decoder.") :]] = f.get_tensor(key)
        missing, unexpected = model.load_state_dict(state, strict=True)
        if missing or unexpected:
            raise RuntimeError(f"Vocoder weight mismatch: missing={missing}, unexpected={unexpected}")
        model.to(device=device, dtype=dtype).eval()
        with torch.inference_mode():
            model.quantizer.precompute()
        return model

    @torch.inference_mode()
    def forward(self, codes_bkt: torch.Tensor) -> torch.Tensor:
        if codes_bkt.shape[1] != self.num_quantizers:
            raise ValueError(f"Expected {self.num_quantizers} codebooks, got {codes_bkt.shape[1]}")
        hidden = self.quantizer.decode(codes_bkt)
        hidden = self.pre_conv(hidden).transpose(1, 2)
        hidden = self.pre_transformer(hidden).permute(0, 2, 1)
        for pair in self.upsample:
            for block in pair:
                hidden = block(hidden)
        wav = hidden
        for block in self.decoder:
            wav = block(wav)
        return wav.clamp(min=-1.0, max=1.0)

    @torch.inference_mode()
    def decode_frames(
        self,
        codes_tk: np.ndarray | list[int] | torch.Tensor,
        chunk_size: int = 300,
        left_context_size: int = 25,
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Decode [num_frames, 16] codes -> 1D float32 waveform [-1, 1] at 24 kHz.

        Returns (audio_f32, timing_dict) with explicit H2D/D2H transfer and compute times.
        """
        device = next(self.parameters()).device
        t0 = time.perf_counter()
        if isinstance(codes_tk, torch.Tensor):
            arr = codes_tk.detach().to(device="cpu", dtype=torch.long)
        else:
            arr = torch.as_tensor(codes_tk, dtype=torch.long)
        if arr.ndim == 1:
            arr = arr.view(-1, self.num_quantizers)
        if arr.numel() == 0:
            return np.zeros(0, dtype=np.float32), {"transfer_ms": 0.0, "vocoder_ms": 0.0}
        codes = arr.clamp(min=0).transpose(0, 1).unsqueeze(0).contiguous().to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_h2d = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        wavs = []
        total_frames = codes.shape[-1]
        start = 0
        while start < total_frames:
            end = min(start + chunk_size, total_frames)
            ctx = left_context_size if start - left_context_size > 0 else start
            chunk = codes[..., start - ctx : end]
            wav_chunk = self.forward(chunk)
            wavs.append(wav_chunk[..., ctx * self.samples_per_frame :])
            start = end
        full_wav = torch.cat(wavs, dim=-1).squeeze(0).squeeze(0).float()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_compute = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        audio_np = full_wav.cpu().numpy()
        t_d2h = (time.perf_counter() - t2) * 1000.0
        return audio_np, {"transfer_ms": t_h2d + t_d2h, "vocoder_ms": t_compute}


def pcm_float_to_int16(audio: np.ndarray) -> np.ndarray:
    clipped = np.clip(audio, -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16)


def encode_wav_bytes(audio: np.ndarray, sample_rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_float_to_int16(audio).tobytes())
    return buf.getvalue()


def save_wav(path: str | Path, audio: np.ndarray, sample_rate: int = 24000) -> None:
    Path(path).write_bytes(encode_wav_bytes(audio, sample_rate))
