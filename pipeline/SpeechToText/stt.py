"""Reconhecimento de fala (STT) local baseado em Faster-Whisper (CTranslate2)."""

from __future__ import annotations

import argparse
import asyncio
import io
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from faster_whisper import WhisperModel

from pipeline.config import PipelineConfig, load_environment


@dataclass(frozen=True)
class TranscriptionResult:
    """Resultado estruturado da etapa de Speech-to-Text."""

    text: str
    language: str
    language_probability: float
    elapsed_seconds: float


class WhisperSTT:
    """Wrapper reutilizável para transcrição local com Faster-Whisper."""

    def __init__(
        self,
        model_size: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
        language: str | None = "pt",
        vad_filter: bool = True,
        model: Any | None = None,
    ) -> None:
        load_environment()
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.vad_filter = vad_filter
        self._model = model if model is not None else WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
        )

    @classmethod
    def from_config(cls, config: PipelineConfig) -> "WhisperSTT":
        return cls(
            model_size=config.stt_model,
            device=config.stt_device,
            compute_type=config.stt_compute_type,
            language=config.stt_language,
            vad_filter=config.stt_vad_filter,
        )

    def transcribe(self, audio_source: Path | str | bytes | io.BytesIO) -> TranscriptionResult:
        """Transcreve áudio de arquivo em disco ou buffer WAV na memória RAM."""
        if isinstance(audio_source, bytes):
            source: str | io.BytesIO = io.BytesIO(audio_source)
        elif isinstance(audio_source, io.BytesIO):
            audio_source.seek(0)
            source = audio_source
        else:
            source = str(audio_source)

        start = time.perf_counter()
        segments, info = self._model.transcribe(
            source,
            language=self.language,
            vad_filter=self.vad_filter,
        )
        text = " ".join(segment.text.strip() for segment in segments if segment.text.strip()).strip()
        elapsed = time.perf_counter() - start

        return TranscriptionResult(
            text=text,
            language=getattr(info, "language", self.language or ""),
            language_probability=float(getattr(info, "language_probability", 0.0)),
            elapsed_seconds=elapsed,
        )

    async def transcribe_async(
        self,
        audio_source: Path | str | bytes | io.BytesIO,
    ) -> TranscriptionResult:
        """Executa a transcrição em thread separada para não bloquear o event loop."""
        return await asyncio.to_thread(self.transcribe, audio_source)


def main() -> None:
    config = PipelineConfig()
    parser = argparse.ArgumentParser(description="Transcreve um arquivo WAV usando Faster-Whisper.")
    parser.add_argument(
        "audio",
        nargs="?",
        type=Path,
        default=config.input_wav_path,
        help=f"Caminho do arquivo WAV (padrão: {config.input_wav_path}).",
    )
    parser.add_argument(
        "--model",
        default=config.stt_model,
        help=f"Modelo Faster-Whisper (padrão: {config.stt_model}).",
    )
    parser.add_argument(
        "--language",
        default=config.stt_language,
        help=f"Código do idioma (padrão: {config.stt_language}).",
    )
    args = parser.parse_args()

    stt = WhisperSTT(model_size=args.model, language=args.language)
    result = stt.transcribe(args.audio)
    print(f"Idioma detectado: {result.language} ({result.language_probability:.1%})")
    print(f"Tempo de execução: {result.elapsed_seconds:.2f} segundos")
    print(f"Texto transcrito: {result.text or '[nenhuma fala detectada]'}")


if __name__ == "__main__":
    main()
