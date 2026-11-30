"""Entrypoint do Orquestrador E2E com busca na internet (modo 'auto' por padrão)."""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pipeline.PipeEnd2End.engine import run_cli


def main() -> None:
    # Usa roteamento inteligente por padrão (use `--web on` para forçar busca em 100% das perguntas)
    run_cli(default_web_mode="auto")


if __name__ == "__main__":
    main()
