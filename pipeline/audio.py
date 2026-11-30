"""Utilitários de captura, transcodificação em RAM, reprodução e sanitização de áudio."""

from __future__ import annotations

import io
import logging
import re
import wave
from pathlib import Path

import av
import numpy as np
import pyaudio

logger = logging.getLogger(__name__)

# Faixas Unicode comuns de emojis/pictógrafos e seletores de variação
_EMOJI_PATTERN = re.compile(
    "["
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0000FE0E-\U0000FE0F"
    "\U0000200D"
    "]+",
    flags=re.UNICODE,
)
_MARKDOWN_LINK_PATTERN = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MARKDOWN_SYMBOL_PATTERN = re.compile(r"[*_`#~>|]+")
_WHITESPACE_PATTERN = re.compile(r"\s+")


def sanitize_for_tts(text: str) -> str:
    """Remove emojis, marcações Markdown e espaços extras antes da síntese vocal."""
    if not text:
        return ""
    cleaned = _MARKDOWN_LINK_PATTERN.sub(r"\1", text)
    cleaned = _EMOJI_PATTERN.sub(" ", cleaned)
    cleaned = _MARKDOWN_SYMBOL_PATTERN.sub("", cleaned)
    cleaned = _WHITESPACE_PATTERN.sub(" ", cleaned).strip()
    return cleaned


def pcm_to_wav_bytes(
    pcm_data: bytes,
    sample_rate: int,
    channels: int = 1,
    sample_width: int = 2,
) -> bytes:
    """Empacota bytes PCM brutos em um buffer WAV na memória RAM."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(sample_width)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm_data)
    return buffer.getvalue()


def float_audio_to_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    """Converte array float32/float64 [-1.0, 1.0] em WAV PCM 16-bit mono na RAM."""
    clipped = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    pcm_int16 = (clipped * 32767.0).astype("<i2")
    return pcm_to_wav_bytes(pcm_int16.tobytes(), sample_rate=sample_rate, channels=1, sample_width=2)


def save_wav_bytes(wav_bytes: bytes, output_path: Path | str) -> Path:
    """Salva bytes WAV em disco criando diretórios pais quando necessário."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(wav_bytes)
    return target


def record_audio_wav_bytes(
    duration_seconds: float = 4.0,
    sample_rate: int = 16000,
    channels: int = 1,
    chunk_size: int = 1024,
) -> bytes:
    """Captura áudio do microfone via PyAudio com liberação garantida de recursos."""
    audio_interface = pyaudio.PyAudio()
    stream = None
    try:
        sample_width = audio_interface.get_sample_size(pyaudio.paInt16)
        total_chunks = max(1, round((sample_rate / chunk_size) * duration_seconds))
        stream = audio_interface.open(
            format=pyaudio.paInt16,
            channels=channels,
            rate=sample_rate,
            input=True,
            frames_per_buffer=chunk_size,
        )
        frames = [
            stream.read(chunk_size, exception_on_overflow=False)
            for _ in range(total_chunks)
        ]
    finally:
        if stream is not None:
            try:
                stream.stop_stream()
            finally:
                stream.close()
        audio_interface.terminate()

    return pcm_to_wav_bytes(
        b"".join(frames),
        sample_rate=sample_rate,
        channels=channels,
        sample_width=sample_width,
    )


def record_audio_to_file(
    output_path: Path | str,
    duration_seconds: float = 4.0,
    sample_rate: int = 16000,
    channels: int = 1,
    chunk_size: int = 1024,
) -> bytes:
    """Grava áudio pelo microfone, salva no caminho informado e retorna os bytes WAV."""
    wav_bytes = record_audio_wav_bytes(
        duration_seconds=duration_seconds,
        sample_rate=sample_rate,
        channels=channels,
        chunk_size=chunk_size,
    )
    save_wav_bytes(wav_bytes, output_path)
    return wav_bytes


def mp3_bytes_to_wav_bytes(
    mp3_source: bytes | io.BytesIO,
    sample_rate: int = 24000,
) -> bytes:
    """Transcodifica MP3 em RAM para WAV PCM 16-bit mono na taxa configurada via PyAV."""
    if isinstance(mp3_source, bytes):
        src = io.BytesIO(mp3_source)
    else:
        src = mp3_source
        src.seek(0)

    dst = io.BytesIO()
    resampler = av.AudioResampler(format="s16", layout="mono", rate=sample_rate)

    with av.open(src, mode="r", format="mp3") as inp, av.open(dst, mode="w", format="wav") as out:
        out_stream = out.add_stream("pcm_s16le", rate=sample_rate, layout="mono")

        for frame in inp.decode(audio=0):
            for resampled in resampler.resample(frame):
                resampled.pts = None
                for packet in out_stream.encode(resampled):
                    out.mux(packet)

        # Flush do resampler e do encoder para não cortar o final da fala
        for resampled in resampler.resample(None):
            resampled.pts = None
            for packet in out_stream.encode(resampled):
                out.mux(packet)

        for packet in out_stream.encode():
            out.mux(packet)

    return dst.getvalue()


def play_wav_bytes(wav_bytes: bytes, chunk_frames: int = 1024) -> None:
    """Reproduz áudio WAV diretamente da RAM via PyAudio (multiplataforma)."""
    if not wav_bytes:
        logger.warning("Buffer WAV vazio; reprodução ignorada.")
        return

    with wave.open(io.BytesIO(wav_bytes), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        frame_rate = wav_file.getframerate()

        audio_interface = pyaudio.PyAudio()
        stream = None
        try:
            stream = audio_interface.open(
                format=audio_interface.get_format_from_width(sample_width),
                channels=channels,
                rate=frame_rate,
                output=True,
            )
            data = wav_file.readframes(chunk_frames)
            while data:
                stream.write(data)
                data = wav_file.readframes(chunk_frames)
        finally:
            if stream is not None:
                try:
                    stream.stop_stream()
                finally:
                    stream.close()
            audio_interface.terminate()
