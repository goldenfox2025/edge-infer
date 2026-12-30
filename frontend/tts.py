"""High-level Qwen3-TTS 12Hz 0.6B CustomVoice pipeline for edge-infer.

Combines:
- Native C++/CUDA Talker (28L) + Code Predictor (5L) via `model_bridge.TtsModel`
- Standalone 12Hz neural vocoder (`frontend.tts_vocoder.Qwen3TtsVocoder12Hz`)
- Streaming chunked waveform synthesis for low first-audio latency.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Callable, Iterator

import numpy as np
import torch
from transformers import AutoTokenizer

from frontend.tts_vocoder import Qwen3TtsVocoder12Hz, encode_wav_bytes, save_wav


@dataclass
class TtsSynthesisStats:
    num_frames: int
    audio_seconds: float
    prefill_ms: float
    decode_ms: float
    vocoder_ms: float
    transfer_ms: float
    total_ms: float
    rtf: float
    stopped_by_eos: bool


class Qwen3TtsPipeline:
    """Single-user local speech synthesizer backed by native CUDA Talker + 12Hz vocoder."""

    def __init__(
        self,
        model_dir: str | Path,
        max_context_tokens: int = 1024,
        graph: bool = True,
        vocoder_device: str = "cuda",
        vocoder_dtype: torch.dtype = torch.float32,
    ):
        import model_bridge

        self.model_dir = Path(model_dir)
        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        self.native_model = model_bridge.TtsModel.from_pretrained(str(self.model_dir))
        self.session = self.native_model.new_session(
            max_context_tokens=max_context_tokens, graph=graph
        )
        self.vocoder = Qwen3TtsVocoder12Hz.from_pretrained(
            self.model_dir / "speech_tokenizer", device=vocoder_device, dtype=vocoder_dtype
        )
        self.load_ms = (time.perf_counter() - t0) * 1000.0

    @property
    def sample_rate(self) -> int:
        return self.vocoder.sample_rate

    @property
    def speakers(self) -> list[str]:
        return list(self.native_model.speakers)

    @property
    def languages(self) -> list[str]:
        return list(self.native_model.languages)

    def format_prompt_ids(self, text: str) -> list[int]:
        prompt = f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"
        return [int(i) for i in self.tokenizer.encode(prompt, add_special_tokens=False)]

    def synthesize(
        self,
        text: str,
        speaker: str = "vivian",
        language: str = "auto",
        non_streaming_mode: bool = True,
        max_new_tokens: int = 512,
        temperature: float = 0.9,
        top_p: float = 1.0,
        top_k: int = 50,
        repetition_penalty: float = 1.05,
        subtalker_temperature: float = 0.9,
        subtalker_top_p: float = 1.0,
        subtalker_top_k: int = 50,
        seed: int = 42,
    ) -> tuple[np.ndarray, TtsSynthesisStats]:
        t_start = time.perf_counter()
        input_ids = self.format_prompt_ids(text)
        res = self.session.synthesize_custom_voice(
            input_ids=input_ids,
            speaker=speaker,
            language=language,
            non_streaming_mode=non_streaming_mode,
            max_new_tokens=max_new_tokens,
            min_new_tokens=2,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            subtalker_temperature=subtalker_temperature,
            subtalker_top_p=subtalker_top_p,
            subtalker_top_k=subtalker_top_k,
            seed=seed,
        )
        codes_np = np.asarray(res.codes, dtype=np.int64).reshape(res.num_frames, res.num_codebooks)
        audio, voc_stats = self.vocoder.decode_frames(codes_np)
        total_ms = (time.perf_counter() - t_start) * 1000.0
        audio_sec = len(audio) / float(self.sample_rate) if len(audio) else 0.0
        rtf = (total_ms / 1000.0) / audio_sec if audio_sec > 0 else 0.0
        stats = TtsSynthesisStats(
            num_frames=res.num_frames,
            audio_seconds=audio_sec,
            prefill_ms=res.prefill_ms,
            decode_ms=res.decode_ms,
            vocoder_ms=voc_stats["vocoder_ms"],
            transfer_ms=voc_stats["transfer_ms"],
            total_ms=total_ms,
            rtf=rtf,
            stopped_by_eos=res.stopped_by_eos,
        )
        return audio, stats

    def synthesize_wav_bytes(self, text: str, **kwargs) -> tuple[bytes, TtsSynthesisStats]:
        audio, stats = self.synthesize(text, **kwargs)
        return encode_wav_bytes(audio, self.sample_rate), stats

    def synthesize_streaming_chunks(
        self,
        text: str,
        speaker: str = "vivian",
        language: str = "auto",
        chunk_frames: int = 8,
        left_context_frames: int = 12,
        on_chunk: Callable[[np.ndarray, int], bool | None] | None = None,
        **kwargs,
    ) -> TtsSynthesisStats:
        """Stream decoded 24 kHz audio chunks as soon as every `chunk_frames` complete."""
        t_start = time.perf_counter()
        input_ids = self.format_prompt_ids(text)
        accumulated: list[list[int]] = []
        emitted_frames = 0
        total_voc_ms = 0.0
        total_xfer_ms = 0.0
        chunk_idx = 0

        def emit_slice(end_frame: int) -> bool:
            nonlocal emitted_frames, total_voc_ms, total_xfer_ms, chunk_idx
            if end_frame <= emitted_frames:
                return True
            ctx_start = max(0, emitted_frames - left_context_frames)
            ctx = emitted_frames - ctx_start
            window = np.asarray(accumulated[ctx_start:end_frame], dtype=np.int64)
            audio_win, vstats = self.vocoder.decode_frames(
                window, chunk_size=len(window), left_context_size=0
            )
            total_voc_ms += vstats["vocoder_ms"]
            total_xfer_ms += vstats["transfer_ms"]
            chunk_audio = audio_win[ctx * self.vocoder.samples_per_frame :]
            emitted_frames = end_frame
            keep_going = True
            if on_chunk is not None:
                ret = on_chunk(chunk_audio, chunk_idx)
                if ret is False:
                    keep_going = False
            chunk_idx += 1
            return keep_going

        def on_frame(frame_codes: list[int], _frame_idx: int) -> bool:
            accumulated.append(frame_codes)
            if len(accumulated) - emitted_frames >= chunk_frames:
                return emit_slice(len(accumulated))
            return True

        res = self.session.synthesize_custom_voice(
            input_ids=input_ids,
            speaker=speaker,
            language=language,
            frame_callback=on_frame,
            **kwargs,
        )
        if len(accumulated) > emitted_frames:
            emit_slice(len(accumulated))
        total_ms = (time.perf_counter() - t_start) * 1000.0
        audio_sec = (emitted_frames * self.vocoder.samples_per_frame) / float(self.sample_rate)
        rtf = (total_ms / 1000.0) / audio_sec if audio_sec > 0 else 0.0
        return TtsSynthesisStats(
            num_frames=res.num_frames,
            audio_seconds=audio_sec,
            prefill_ms=res.prefill_ms,
            decode_ms=res.decode_ms,
            vocoder_ms=total_voc_ms,
            transfer_ms=total_xfer_ms,
            total_ms=total_ms,
            rtf=rtf,
            stopped_by_eos=res.stopped_by_eos,
        )


__all__ = ["Qwen3TtsPipeline", "TtsSynthesisStats", "encode_wav_bytes", "save_wav"]
