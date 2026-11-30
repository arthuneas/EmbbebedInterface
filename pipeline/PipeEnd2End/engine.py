"""Motor unificado e assíncrono do pipeline E2E (STT -> Busca Web -> LLM -> TTS)."""

from __future__ import annotations

import argparse
import asyncio
import csv
import logging
import os
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pipeline.audio import play_wav_bytes, record_audio_wav_bytes, save_wav_bytes
from pipeline.config import PipelineConfig, load_environment
from pipeline.LLM.base import FallbackLLM, LLMProvider
from pipeline.LLM.LlmCloud.llmGemini import GeminiLLM
from pipeline.LLM.LlmCloud.llmGroq import GroqLLM
from pipeline.LLM.LlmLocal.llmLocal import OllamaLLM
from pipeline.LLM.web_search import WebSearcher, needs_web_search
from pipeline.SpeechToText.stt import WhisperSTT
from pipeline.TextToSpeech.base import TTSProvider
from pipeline.TextToSpeech.TTSCloud.ttsCloud import EdgeTTSProvider
from pipeline.TextToSpeech.TTSLocal.tts import KokoroTTSProvider

logger = logging.getLogger(__name__)

WebMode = Literal["off", "auto", "on"]


@dataclass(frozen=True)
class TurnResult:
    """Resultado completo e telemetria de um turno conversacional."""

    detected_speech: bool
    transcript: str
    web_triggered: bool
    web_context: str
    answer_text: str
    wav_bytes: bytes
    stt_seconds: float
    web_seconds: float
    llm_seconds: float
    tts_seconds: float
    llm_provider: str = ""
    tts_provider: str = ""
    used_fallback: bool = False

    @property
    def total_latency_seconds(self) -> float:
        return self.stt_seconds + self.web_seconds + self.llm_seconds + self.tts_seconds


class VoiceOrchestrator:
    """Coordena STT, Busca Web, LLM e TTS de forma não-bloqueante em RAM."""

    def __init__(
        self,
        *,
        stt: WhisperSTT,
        llm: LLMProvider,
        tts: TTSProvider,
        config: PipelineConfig | None = None,
        searcher: WebSearcher | None = None,
        web_mode: WebMode = "off",
        save_audio: bool = False,
        save_metrics: bool = False,
    ) -> None:
        self.config = config or PipelineConfig()
        self.stt = stt
        self.llm = llm
        self.tts = tts
        self.searcher = searcher or WebSearcher.from_config(self.config)
        self.web_mode: WebMode = web_mode
        self.save_audio = save_audio
        self.save_metrics = save_metrics

    def _should_search_web(self, transcript: str) -> bool:
        if self.web_mode == "on":
            return True
        if self.web_mode == "auto":
            return needs_web_search(transcript)
        return False

    def _append_metrics_csv(self, result: TurnResult) -> None:
        csv_path = self.config.metrics_csv_path
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not csv_path.exists()

        with csv_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            if write_header:
                writer.writerow(
                    [
                        "timestamp_utc",
                        "web_mode",
                        "detected_speech",
                        "web_triggered",
                        "llm_provider",
                        "tts_provider",
                        "used_fallback",
                        "stt_s",
                        "web_s",
                        "llm_s",
                        "tts_s",
                        "total_s",
                        "transcript",
                        "answer_text",
                    ]
                )
            writer.writerow(
                [
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    self.web_mode,
                    result.detected_speech,
                    result.web_triggered,
                    result.llm_provider,
                    result.tts_provider,
                    result.used_fallback,
                    f"{result.stt_seconds:.3f}",
                    f"{result.web_seconds:.3f}",
                    f"{result.llm_seconds:.3f}",
                    f"{result.tts_seconds:.3f}",
                    f"{result.total_latency_seconds:.3f}",
                    result.transcript,
                    result.answer_text,
                ]
            )

    async def process_audio_bytes(self, wav_bytes: bytes) -> TurnResult:
        """Executa o pipeline completo sobre bytes WAV (microfone local ou WebSocket ESP32)."""
        if self.save_audio:
            await asyncio.to_thread(save_wav_bytes, wav_bytes, self.config.input_wav_path)

        # 1. STT (Faster-Whisper em thread dedicada)
        stt_res = await self.stt.transcribe_async(wav_bytes)
        logger.info("STT (%.2fs): %s", stt_res.elapsed_seconds, stt_res.text or "[silêncio]")

        if not stt_res.text:
            result = TurnResult(
                detected_speech=False,
                transcript="",
                web_triggered=False,
                web_context="",
                answer_text="",
                wav_bytes=b"",
                stt_seconds=stt_res.elapsed_seconds,
                web_seconds=0.0,
                llm_seconds=0.0,
                tts_seconds=0.0,
            )
            if self.save_metrics:
                await asyncio.to_thread(self._append_metrics_csv, result)
            return result

        # 2. Busca Web condicional (RAG leve com degradação elegante)
        web_triggered = self._should_search_web(stt_res.text)
        web_context = ""
        web_seconds = 0.0
        if web_triggered:
            search_res = await self.searcher.search_async(stt_res.text)
            web_context = search_res.context
            web_seconds = search_res.elapsed_seconds
            logger.info("Busca Web (%.2fs): %d chars", web_seconds, len(web_context))

        # 3. Inferência LLM (assíncrona, com suporte a FallbackLLM)
        llm_res = await self.llm.generate(
            stt_res.text,
            web_context=web_context,
            system_prompt=self.config.system_prompt,
        )
        logger.info(
            "LLM [%s/%s] (%.2fs, fallback=%s): %s",
            llm_res.provider,
            llm_res.model,
            llm_res.elapsed_seconds,
            llm_res.used_fallback,
            llm_res.text,
        )

        # 4. Síntese de Voz (WAV PCM 16-bit mono 24 kHz em RAM)
        tts_res = await self.tts.synthesize(llm_res.text)
        logger.info(
            "TTS [%s/%s] (%.2fs): %d bytes WAV",
            tts_res.provider,
            tts_res.voice,
            tts_res.elapsed_seconds,
            len(tts_res.wav_bytes),
        )

        if self.save_audio:
            await asyncio.to_thread(save_wav_bytes, tts_res.wav_bytes, self.config.output_wav_path)

        result = TurnResult(
            detected_speech=True,
            transcript=stt_res.text,
            web_triggered=web_triggered,
            web_context=web_context,
            answer_text=llm_res.text,
            wav_bytes=tts_res.wav_bytes,
            stt_seconds=stt_res.elapsed_seconds,
            web_seconds=web_seconds,
            llm_seconds=llm_res.elapsed_seconds,
            tts_seconds=tts_res.elapsed_seconds,
            llm_provider=llm_res.provider,
            tts_provider=tts_res.provider,
            used_fallback=llm_res.used_fallback,
        )

        if self.save_metrics:
            await asyncio.to_thread(self._append_metrics_csv, result)

        return result

    async def run_microphone_turn(self, *, play_audio: bool = True) -> TurnResult:
        """Captura áudio do microfone, processa o turno e reproduz a resposta."""
        print(f"\n[GRAVANDO POR {self.config.record_seconds:.1f}s... Fale sua pergunta!]")
        wav_in = await asyncio.to_thread(
            record_audio_wav_bytes,
            self.config.record_seconds,
            self.config.input_sample_rate,
            self.config.input_channels,
            self.config.chunk_size,
        )
        print("[GRAVAÇÃO FINALIZADA! Processando...]")

        result = await self.process_audio_bytes(wav_in)
        self.print_report(result)

        if play_audio and result.wav_bytes:
            print("[ROBÔ FALANDO...]")
            await asyncio.to_thread(play_wav_bytes, result.wav_bytes)

        return result

    def print_report(self, result: TurnResult) -> None:
        """Exibe resumo objetivo de transcrição, resposta e latências por estágio."""
        if not result.detected_speech:
            print(f"[Nenhuma fala detectada no áudio (VAD: {result.stt_seconds:.2f}s).]")
            return

        status = (
            "DENTRO DA META"
            if result.total_latency_seconds <= self.config.latency_target_seconds
            else "ACIMA DA META"
        )
        print("\n" + "-" * 56)
        print(f"Pergunta:        {result.transcript}")
        print(f"Resposta:        {result.answer_text}")
        print("-" * 56)
        print(f"STT:             {result.stt_seconds:.2f} s")
        if result.web_triggered:
            print(f"Busca Web:       {result.web_seconds:.2f} s")
        print(f"LLM ({result.llm_provider}):     {result.llm_seconds:.2f} s")
        print(f"TTS ({result.tts_provider}): {result.tts_seconds:.2f} s")
        print(f"LATÊNCIA TOTAL:  {result.total_latency_seconds:.2f} s [{status} <= {self.config.latency_target_seconds:.1f} s]")
        print("-" * 56)


def build_llm_provider(
    primary: Literal["groq", "gemini", "ollama"],
    config: PipelineConfig,
    *,
    enable_fallback: bool = True,
) -> LLMProvider:
    """Instancia o LLM escolhido e opcionalmente acopla provedores disponíveis como fallback."""
    load_environment()

    def _create(name: str) -> LLMProvider:
        if name == "groq":
            return GroqLLM.from_config(config)
        if name == "gemini":
            return GeminiLLM.from_config(config)
        if name == "ollama":
            return OllamaLLM.from_config(config)
        raise ValueError(f"Provedor LLM desconhecido: {name}")

    providers: list[LLMProvider] = [_create(primary)]
    if not enable_fallback:
        return providers[0]

    fallback_order = [p for p in ("groq", "gemini", "ollama") if p != primary]
    for candidate in fallback_order:
        try:
            if candidate == "groq" and not os.environ.get("GROQ_API_KEY"):
                continue
            if candidate == "gemini" and not os.environ.get("GEMINI_API_KEY"):
                continue
            providers.append(_create(candidate))
        except Exception as exc:
            logger.debug("Fallback '%s' indisponível neste ambiente: %s", candidate, exc)

    return FallbackLLM(providers) if len(providers) > 1 else providers[0]


def build_tts_provider(
    name: Literal["edge", "kokoro"],
    config: PipelineConfig,
) -> TTSProvider:
    """Instancia o motor TTS configurado (Edge-TTS em nuvem ou Kokoro offline)."""
    if name == "edge":
        return EdgeTTSProvider.from_config(config)
    if name == "kokoro":
        return KokoroTTSProvider.from_config(config)
    raise ValueError(f"Provedor TTS desconhecido: {name}")


def build_arg_parser(default_web_mode: WebMode) -> argparse.ArgumentParser:
    config = PipelineConfig()
    parser = argparse.ArgumentParser(
        description="Orquestrador assíncrono do robô educacional PIBITI (STT -> Web -> LLM -> TTS)."
    )
    parser.add_argument(
        "--web",
        choices=("off", "auto", "on"),
        default=default_web_mode,
        help=f"Modo de busca na internet via DDGS (padrão: {default_web_mode}).",
    )
    parser.add_argument(
        "--llm",
        choices=("groq", "gemini", "ollama"),
        default="groq",
        help="Provedor principal de LLM (padrão: groq).",
    )
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="Desativa fallback automático para outros LLMs disponíveis.",
    )
    parser.add_argument(
        "--tts",
        choices=("edge", "kokoro"),
        default="edge",
        help="Motor de síntese de voz (padrão: edge).",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=config.record_seconds,
        help=f"Duração da gravação em segundos (padrão: {config.record_seconds}).",
    )
    parser.add_argument(
        "--loop",
        action="store_true",
        help="Mantém o robô em conversa contínua até o usuário digitar 'q'.",
    )
    parser.add_argument(
        "--save-audio",
        action="store_true",
        help="Salva audio.wav e Resposta.wav em disco para depuração.",
    )
    parser.add_argument(
        "--metrics",
        action="store_true",
        help="Registra as latências de cada interação em logs/metrics.csv.",
    )
    parser.add_argument(
        "--no-play",
        action="store_true",
        help="Não reproduz o áudio sintetizado (útil para benchmarks).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Ativa logs detalhados (DEBUG).",
    )
    return parser


async def _run_async_cli(args: argparse.Namespace) -> None:
    config = replace(PipelineConfig(), record_seconds=args.seconds)
    print(f"[Inicializando pipeline: STT={config.stt_model}, LLM={args.llm}, TTS={args.tts}, Web={args.web}]")

    stt = WhisperSTT.from_config(config)
    llm = build_llm_provider(args.llm, config, enable_fallback=not args.no_fallback)
    tts = build_tts_provider(args.tts, config)

    orchestrator = VoiceOrchestrator(
        stt=stt,
        llm=llm,
        tts=tts,
        config=config,
        web_mode=args.web,
        save_audio=args.save_audio,
        save_metrics=args.metrics,
    )
    print("[Pronto!]")

    if not args.loop:
        input("Pressione [ENTER] para falar...")
        await orchestrator.run_microphone_turn(play_audio=not args.no_play)
        return

    while True:
        cmd = input("\nPressione [ENTER] para falar (ou 'q' + ENTER para sair): ").strip().lower()
        if cmd in {"q", "sair", "exit"}:
            print("[Encerrando pipeline.]")
            break
        await orchestrator.run_microphone_turn(play_audio=not args.no_play)


def run_cli(default_web_mode: WebMode = "off", argv: list[str] | None = None) -> None:
    parser = build_arg_parser(default_web_mode=default_web_mode)
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="[%(levelname)s] %(name)s: %(message)s",
    )
    asyncio.run(_run_async_cli(args))
