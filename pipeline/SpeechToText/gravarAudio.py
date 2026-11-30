"""Utilitário de captura local de áudio via microfone (PyAudio)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pipeline.audio import record_audio_to_file
from pipeline.config import PipelineConfig


def main() -> None:
    config = PipelineConfig()
    parser = argparse.ArgumentParser(description="Grava áudio do microfone em WAV 16 kHz mono.")
    parser.add_argument(
        "-d",
        "--duration",
        type=float,
        default=config.record_seconds,
        help=f"Duração da gravação em segundos (padrão: {config.record_seconds}).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=config.input_wav_path,
        help=f"Caminho do arquivo WAV de saída (padrão: {config.input_wav_path}).",
    )
    args = parser.parse_args()

    print(f"[GRAVANDO POR {args.duration:.1f}s a {config.input_sample_rate} Hz... Fale agora!]")
    record_audio_to_file(
        output_path=args.output,
        duration_seconds=args.duration,
        sample_rate=config.input_sample_rate,
        channels=config.input_channels,
        chunk_size=config.chunk_size,
    )
    print(f"[Áudio salvo em]: {args.output}")


if __name__ == "__main__":
    main()
