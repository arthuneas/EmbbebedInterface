"""Configuração centralizada do pipeline de voz e gestão de variáveis de ambiente."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIPELINE_DIR = Path(__file__).resolve().parent
ENV_FILE = PROJECT_ROOT / ".env"

DEFAULT_INPUT_WAV = PIPELINE_DIR / "SpeechToText" / "audio.wav"
DEFAULT_OUTPUT_WAV = PIPELINE_DIR / "TextToSpeech" / "Resposta.wav"
DEFAULT_METRICS_CSV = PROJECT_ROOT / "logs" / "metrics.csv"

DEFAULT_SYSTEM_PROMPT = (
    "Você é um robô educacional muito simpático e prestativo. "
    "Responda à criança em no máximo 2 frases curtas e simples "
    "(até 25 palavras no total). Se houver informações da internet no contexto, "
    "use-as de forma natural; se faltarem dados exatos, seja sincero. "
    "Responda apenas em texto puro, sem emojis, asteriscos ou formatação Markdown."
)


def load_environment(env_path: Path | None = None) -> None:
    """Carrega variáveis do arquivo .env na raiz do projeto sem sobrescrever o ambiente."""
    load_dotenv(dotenv_path=env_path or ENV_FILE, override=False)


def require_env(var_name: str) -> str:
    """Retorna uma variável de ambiente obrigatória ou lança erro explicativo."""
    load_environment()
    value = os.environ.get(var_name, "").strip()
    if not value:
        raise RuntimeError(
            f"Variável de ambiente '{var_name}' não configurada. "
            f"Defina-a em '{ENV_FILE}' (veja o modelo em '.env.example')."
        )
    return value


@dataclass(frozen=True)
class PipelineConfig:
    """Parâmetros unificados de áudio, STT, busca web, LLM, TTS e telemetria."""

    # Captura de áudio (16 kHz é a taxa nativa do Faster-Whisper)
    input_sample_rate: int = 16000
    input_channels: int = 1
    chunk_size: int = 1024
    record_seconds: float = 4.0

    # Saída de áudio (WAV PCM 16-bit mono 24 kHz pronto para o ESP32)
    output_sample_rate: int = 24000

    # STT (Faster-Whisper)
    stt_model: str = "base"
    stt_device: str = "cpu"
    stt_compute_type: str = "int8"
    stt_language: str = "pt"
    stt_vad_filter: bool = True

    # LLM
    groq_model: str = "qwen/qwen3.8-27b"
    gemini_model: str = "gemini-3.8-flash"
    ollama_model: str = "gemma2:2b"
    llm_max_tokens: int = 90
    llm_temperature: float = 0.5
    llm_timeout_seconds: float = 15.0
    groq_reasoning_effort: str = "none"
    system_prompt: str = DEFAULT_SYSTEM_PROMPT

    # Busca Web (DDGS)
    web_timeout_seconds: float = 2.0
    web_region: str = "br-pt"
    web_max_results: int = 2
    web_max_chars: int = 400

    # TTS
    edge_voice: str = "pt-BR-AntonioNeural"
    edge_rate: str = "+15%"
    edge_pitch: str = "+10Hz"
    kokoro_voice: str = "pm_alex"
    kokoro_speed: float = 1.1

    # Telemetria e caminhos opcionais de depuração
    latency_target_seconds: float = 4.0
    input_wav_path: Path = DEFAULT_INPUT_WAV
    output_wav_path: Path = DEFAULT_OUTPUT_WAV
    metrics_csv_path: Path = DEFAULT_METRICS_CSV
