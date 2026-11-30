"""Motor de síntese neural 100% offline via Kokoro TTS (com concatenação segura)."""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np

from pipeline.audio import (
    float_audio_to_wav_bytes,
    play_wav_bytes,
    sanitize_for_tts,
    save_wav_bytes,
)
from pipeline.config import PipelineConfig
from pipeline.TextToSpeech.base import TTSProvider, TTSResult


class KokoroTTSProvider(TTSProvider):
    """Sintetiza voz offline com Kokoro concatenando todos os segmentos sem sobrescrita."""

    name = "kokoro"

    def __init__(
        self,
        voice: str = "pm_alex",
        lang_code: str = "pt-br",
        speed: float = 1.1,
        sample_rate: int = 24000,
        pipeline_instance: Any | None = None,
    ) -> None:
        self.voice = voice
        self.lang_code = lang_code
        self.speed = speed
        self.sample_rate = sample_rate

        if pipeline_instance is not None:
            self._pipe = pipeline_instance
        else:
            try:
                from kokoro import KPipeline
            except ImportError as exc:
                raise ImportError(
                    "Dependência opcional 'kokoro' não instalada no .venv. "
                    "Instale com: pip install kokoro soundfile"
                ) from exc
            self._pipe = KPipeline(lang_code=lang_code)

    @classmethod
    def from_config(cls, config: PipelineConfig) -> "KokoroTTSProvider":
        return cls(
            voice=config.kokoro_voice,
            speed=config.kokoro_speed,
            sample_rate=config.output_sample_rate,
        )

    def _synthesize_sync(self, clean_text: str) -> bytes:
        generator = self._pipe(clean_text, voice=self.voice, speed=self.speed)
        audio_chunks: list[np.ndarray] = []

        for _graphemes, _phonemes, chunk_audio in generator:
            arr = np.asarray(chunk_audio, dtype=np.float32).reshape(-1)
            if arr.size > 0:
                audio_chunks.append(arr)

        if not audio_chunks:
            raise RuntimeError("Kokoro TTS não gerou nenhum segmento de áudio.")

        full_audio = np.concatenate(audio_chunks)
        return float_audio_to_wav_bytes(full_audio, sample_rate=self.sample_rate)

    async def synthesize(self, text: str) -> TTSResult:
        clean_text = sanitize_for_tts(text)
        if not clean_text:
            raise ValueError("Texto vazio após sanitização para Kokoro TTS.")

        start = time.perf_counter()
        wav_bytes = await asyncio.to_thread(self._synthesize_sync, clean_text)
        elapsed = time.perf_counter() - start

        return TTSResult(
            wav_bytes=wav_bytes,
            provider=self.name,
            voice=self.voice,
            sample_rate=self.sample_rate,
            sanitized_text=clean_text,
            elapsed_seconds=elapsed,
        )


async def _run_cli(text: str, voice: str, output: Path | None, play: bool) -> None:
    provider = KokoroTTSProvider(voice=voice)
    result = await provider.synthesize(text)
    if output is not None:
        save_wav_bytes(result.wav_bytes, output)
        print(f"[Áudio salvo em]: {output}")
    print(f"[Kokoro ({result.voice})]: {result.elapsed_seconds:.2f}s ({len(result.wav_bytes)} bytes)")
    if play:
        await asyncio.to_thread(play_wav_bytes, result.wav_bytes)


def main() -> None:
    config = PipelineConfig()
    parser = argparse.ArgumentParser(description="Sintetiza texto offline em WAV 24 kHz via Kokoro.")
    parser.add_argument(
        "text",
        nargs="?",
        default="Oi! Eu sou o robô assistente, e estou muito feliz em poder ajudar você!",
        help="Texto para sintetizar.",
    )
    parser.add_argument("--voice", default=config.kokoro_voice, help=f"Voz Kokoro (padrão: {config.kokoro_voice}).")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Arquivo WAV opcional para salvar.")
    parser.add_argument("--no-play", action="store_true", help="Não reproduz o áudio após gerar.")
    args = parser.parse_args()
    asyncio.run(_run_cli(args.text, voice=args.voice, output=args.output, play=not args.no_play))


if __name__ == "__main__":
    main()

# ==============================================================================
# OPÇÕES DE VOZES (KOKORO TTS — PT-BR)
# ==============================================================================
# 'pm_alex'  -> Masculina jovem e natural (Padrão)
# 'pf_dora'  -> Feminina calma e amigável
# 'pm_santa' -> Masculina profunda e animada
# ==============================================================================
