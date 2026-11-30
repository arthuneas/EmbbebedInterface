"""Motores de síntese neural de voz (nuvem e local)."""

from pipeline.TextToSpeech.base import TTSProvider, TTSResult
from pipeline.TextToSpeech.TTSCloud.ttsCloud import EdgeTTSProvider
from pipeline.TextToSpeech.TTSLocal.tts import KokoroTTSProvider

__all__ = ["EdgeTTSProvider", "KokoroTTSProvider", "TTSProvider", "TTSResult"]
