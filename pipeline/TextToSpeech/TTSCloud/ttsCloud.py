"""Motor de síntese neural em nuvem via Microsoft Edge-TTS + PyAV em memória RAM."""

from __future__ import annotations

import argparse
import asyncio
import io
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import edge_tts

from pipeline.audio import (
    mp3_bytes_to_wav_bytes,
    play_wav_bytes,
    sanitize_for_tts,
    save_wav_bytes,
)
from pipeline.config import PipelineConfig
from pipeline.TextToSpeech.base import TTSProvider, TTSResult


class EdgeTTSProvider(TTSProvider):
    """Sintetiza fala assíncrona via Edge-TTS e transcodifica em RAM para WAV PCM 24 kHz."""

    name = "edge-tts"

    def __init__(
        self,
        voice: str = "pt-BR-AntonioNeural",
        rate: str = "+15%",
        pitch: str = "+10Hz",
        sample_rate: int = 24000,
        communicate_factory: Any | None = None,
    ) -> None:
        self.voice = voice
        self.rate = rate
        self.pitch = pitch
        self.sample_rate = sample_rate
        self._communicate_factory = communicate_factory or edge_tts.Communicate

    @classmethod
    def from_config(cls, config: PipelineConfig) -> "EdgeTTSProvider":
        return cls(
            voice=config.edge_voice,
            rate=config.edge_rate,
            pitch=config.edge_pitch,
            sample_rate=config.output_sample_rate,
        )

    async def synthesize(self, text: str) -> TTSResult:
        clean_text = sanitize_for_tts(text)
        if not clean_text:
            raise ValueError("Texto vazio após sanitização para Edge-TTS.")

        start = time.perf_counter()
        communicator = self._communicate_factory(
            text=clean_text,
            voice=self.voice,
            rate=self.rate,
            pitch=self.pitch,
        )

        mp3_buffer = io.BytesIO()
        async for chunk in communicator.stream():
            if chunk.get("type") == "audio" and chunk.get("data"):
                mp3_buffer.write(chunk["data"])

        if mp3_buffer.tell() == 0:
            raise RuntimeError("Edge-TTS não retornou nenhum chunk de áudio.")

        wav_bytes = await asyncio.to_thread(
            mp3_bytes_to_wav_bytes,
            mp3_buffer,
            self.sample_rate,
        )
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
    provider = EdgeTTSProvider(voice=voice)
    result = await provider.synthesize(text)
    if output is not None:
        save_wav_bytes(result.wav_bytes, output)
        print(f"[Áudio salvo em]: {output}")
    print(f"[Edge-TTS ({result.voice})]: {result.elapsed_seconds:.2f}s ({len(result.wav_bytes)} bytes)")
    if play:
        await asyncio.to_thread(play_wav_bytes, result.wav_bytes)


def main() -> None:
    config = PipelineConfig()
    parser = argparse.ArgumentParser(description="Sintetiza texto em WAV PCM 24 kHz via Edge-TTS.")
    parser.add_argument(
        "text",
        nargs="?",
        default="Oi! Eu sou o robô assistente, e estou muito feliz em poder ajudar você!",
        help="Texto para sintetizar.",
    )
    parser.add_argument("--voice", default=config.edge_voice, help=f"Voz neural (padrão: {config.edge_voice}).")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Arquivo WAV opcional para salvar.")
    parser.add_argument("--no-play", action="store_true", help="Não reproduz o áudio após gerar.")
    args = parser.parse_args()
    asyncio.run(_run_cli(args.text, voice=args.voice, output=args.output, play=not args.no_play))


if __name__ == "__main__":
    main()

# ==============================================================================
# OPÇÕES DE VOZES NEURAIS (MICROSOFT EDGE-TTS)
# ==============================================================================
# --- Vozes Nativas Brasileiras (pt-BR) ---
# "pt-BR-AntonioNeural"             -> Masculina: natural, firme e simpática (Padrão)
# "pt-BR-FranciscaNeural"           -> Feminina: calorosa, natural e expressiva
# "pt-BR-ThalitaMultilingualNeural" -> Feminina: jovem, dinâmica e alegre
#
# --- Vozes Multilíngues (falam PT-BR com naturalidade) ---
# "en-US-AndrewMultilingualNeural"  -> Masculina: jovem e expressiva
# "en-US-BrianMultilingualNeural"   -> Masculina: calorosa e agradável
# "en-US-AvaMultilingualNeural"     -> Feminina: moderna e animada
# "en-US-EmmaMultilingualNeural"    -> Feminina: suave e acolhedora
# ==============================================================================
