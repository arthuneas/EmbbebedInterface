"""Contrato assíncrono comum para motores de síntese neural de voz (TTS)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class TTSResult:
    """Áudio sintetizado em memória no formato WAV PCM 16-bit mono."""

    wav_bytes: bytes
    provider: str
    voice: str
    sample_rate: int
    sanitized_text: str
    elapsed_seconds: float


class TTSProvider(ABC):
    """Interface comum para síntese de voz (nuvem ou local)."""

    name: str = "tts"

    @abstractmethod
    async def synthesize(self, text: str) -> TTSResult:
        """Converte texto em bytes WAV PCM na memória RAM."""
