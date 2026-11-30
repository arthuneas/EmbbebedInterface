"""Testes unitários e de integração com mocks para o pipeline refatorado."""

from __future__ import annotations

import csv
import io
import tempfile
import unittest
import wave
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np

from pipeline.audio import (
    float_audio_to_wav_bytes,
    mp3_bytes_to_wav_bytes,
    pcm_to_wav_bytes,
    sanitize_for_tts,
)
from pipeline.config import PipelineConfig
from pipeline.LLM.base import FallbackLLM, LLMProvider, LLMResponse, build_user_message
from pipeline.LLM.LlmCloud.llmGemini import GeminiLLM
from pipeline.LLM.LlmCloud.llmGroq import GroqLLM
from pipeline.LLM.LlmLocal.llmChoosingRAM import choose_download_model, select_model_name
from pipeline.LLM.LlmLocal.llmLocal import OllamaLLM
from pipeline.LLM.web_search import WebSearcher, needs_web_search
from pipeline.PipeEnd2End.engine import VoiceOrchestrator
from pipeline.SpeechToText.stt import WhisperSTT
from pipeline.TextToSpeech.base import TTSProvider, TTSResult
from pipeline.TextToSpeech.TTSCloud.ttsCloud import EdgeTTSProvider
from pipeline.TextToSpeech.TTSLocal.tts import KokoroTTSProvider


class _DummyLLM(LLMProvider):
    def __init__(self, name: str, response_text: str | None = None, exc: Exception | None = None) -> None:
        self.name = name
        self.response_text = response_text
        self.exc = exc
        self.calls: list[tuple[str, str]] = []

    async def generate(
        self,
        prompt: str,
        *,
        web_context: str = "",
        system_prompt: str | None = None,
    ) -> LLMResponse:
        self.calls.append((prompt, web_context))
        if self.exc is not None:
            raise self.exc
        return LLMResponse(
            text=self.response_text or "",
            provider=self.name,
            model="mock-model",
            elapsed_seconds=0.12,
        )


class _DummyTTS(TTSProvider):
    name = "dummy-tts"

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def synthesize(self, text: str) -> TTSResult:
        self.calls.append(text)
        wav_bytes = pcm_to_wav_bytes(b"\x00\x00" * 240, sample_rate=24000)
        return TTSResult(
            wav_bytes=wav_bytes,
            provider=self.name,
            voice="mock-voice",
            sample_rate=24000,
            sanitized_text=sanitize_for_tts(text),
            elapsed_seconds=0.05,
        )


class AudioAndSanitizationTests(unittest.TestCase):
    def test_sanitize_for_tts_removes_markdown_and_emojis(self) -> None:
        raw = "Olá **criança**! 🤖 Veja [aqui](https://exemplo.com) `código` *legal* #top ✨"
        cleaned = sanitize_for_tts(raw)
        self.assertEqual(cleaned, "Olá criança! Veja aqui código legal top")

    def test_mp3_bytes_to_wav_bytes_produces_pcm16_mono_24khz(self) -> None:
        mp3_buf = io.BytesIO()
        with av.open(mp3_buf, mode="w", format="mp3") as out:
            stream = out.add_stream("mp3", rate=44100, layout="stereo")
            frame = av.AudioFrame.from_ndarray(
                np.zeros((2, 1152), dtype=np.float32),
                format="fltp",
                layout="stereo",
            )
            frame.sample_rate = 44100
            for packet in stream.encode(frame):
                out.mux(packet)
            for packet in stream.encode():
                out.mux(packet)

        wav_bytes = mp3_bytes_to_wav_bytes(mp3_buf.getvalue(), sample_rate=24000)
        with wave.open(io.BytesIO(wav_bytes), "rb") as wav_file:
            self.assertEqual(wav_file.getnchannels(), 1)
            self.assertEqual(wav_file.getsampwidth(), 2)
            self.assertEqual(wav_file.getframerate(), 24000)
            self.assertGreater(wav_file.getnframes(), 0)

    def test_float_audio_to_wav_bytes_valid_header(self) -> None:
        tone = np.zeros(2400, dtype=np.float32)
        wav_bytes = float_audio_to_wav_bytes(tone, sample_rate=24000)
        with wave.open(io.BytesIO(wav_bytes), "rb") as wav_file:
            self.assertEqual(wav_file.getnchannels(), 1)
            self.assertEqual(wav_file.getsampwidth(), 2)
            self.assertEqual(wav_file.getframerate(), 24000)
            self.assertEqual(wav_file.getnframes(), 2400)


class WebSearchAndLLMTests(unittest.IsolatedAsyncioTestCase):
    def test_needs_web_search_routing(self) -> None:
        self.assertTrue(needs_web_search("Qual o último álbum da Ariana Grande?"))
        self.assertTrue(needs_web_search("Como está o tempo hoje em Brasília?"))
        self.assertTrue(needs_web_search("Me fale sobre Deltarune em 2026"))
        self.assertFalse(needs_web_search("Por que o céu é azul?"))
        self.assertFalse(needs_web_search("Quanto é 7 vezes 8?"))
        self.assertFalse(needs_web_search(""))

    def test_build_user_message_omits_empty_web_context(self) -> None:
        self.assertEqual(build_user_message("Oi robô", ""), "Oi robô")
        msg = build_user_message("Oi robô", "Contexto real")
        self.assertIn("Informações atualizadas da internet:\nContexto real", msg)
        self.assertIn("Pergunta: Oi robô", msg)

    def test_web_searcher_truncates_and_degrades_gracefully(self) -> None:
        class _FakeDDGS:
            def __init__(self, timeout: float) -> None:
                self.timeout = timeout

            def __enter__(self) -> "_FakeDDGS":
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def text(self, query: str, region: str, max_results: int) -> list[dict[str, str]]:
                return [{"body": "A" * 300}, {"title": "sem body"}, {"body": "B" * 300}]

        searcher = WebSearcher(max_chars=400, ddgs_factory=_FakeDDGS)
        res = searcher.search("teste")
        self.assertTrue(res.triggered)
        self.assertIsNone(res.error)
        self.assertEqual(len(res.context), 400)

        class _FailingDDGS:
            def __init__(self, timeout: float) -> None:
                pass

            def __enter__(self) -> "_FailingDDGS":
                raise TimeoutError("rede indisponível")

            def __exit__(self, *args: object) -> None:
                return None

        failing = WebSearcher(ddgs_factory=_FailingDDGS)
        res_err = failing.search("teste")
        self.assertEqual(res_err.context, "")
        self.assertTrue(res_err.triggered)
        self.assertIn("rede indisponível", res_err.error or "")

    async def test_groq_llm_async_call_and_empty_guard(self) -> None:
        captured: dict[str, object] = {}

        class _FakeCompletions:
            async def create(self, **kwargs: object) -> object:
                captured.update(kwargs)
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="Oi, amigo!"))]
                )

        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
        llm = GroqLLM(client=fake_client, max_tokens=90, reasoning_effort="none")
        res = await llm.generate("Olá", web_context="notícia")
        self.assertEqual(res.text, "Oi, amigo!")
        self.assertEqual(captured["reasoning_effort"], "none")
        self.assertEqual(captured["max_tokens"], 90)

        class _EmptyCompletions:
            async def create(self, **kwargs: object) -> object:
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="  "))])

        empty_llm = GroqLLM(client=SimpleNamespace(chat=SimpleNamespace(completions=_EmptyCompletions())))
        with self.assertRaises(RuntimeError):
            await empty_llm.generate("Olá")

    async def test_gemini_llm_fallback_without_google_search(self) -> None:
        attempts = 0

        class _FakeModels:
            def generate_content(self, **kwargs: object) -> object:
                nonlocal attempts
                attempts += 1
                if attempts == 1:
                    raise RuntimeError("quota de busca excedida")
                return SimpleNamespace(text="Resposta offline do Gemini.")

        llm = GeminiLLM(client=SimpleNamespace(models=_FakeModels()), enable_google_search=True)
        res = await llm.generate("Pergunta")
        self.assertEqual(attempts, 2)
        self.assertTrue(res.used_fallback)
        self.assertEqual(res.text, "Resposta offline do Gemini.")

    async def test_ollama_llm_supports_dict_and_object_responses(self) -> None:
        fake_mod_dict = SimpleNamespace(chat=lambda model, messages: {"message": {"content": "Olá local!"}})
        res1 = await OllamaLLM(ollama_module=fake_mod_dict).generate("Oi")
        self.assertEqual(res1.text, "Olá local!")

        fake_mod_obj = SimpleNamespace(
            chat=lambda model, messages: SimpleNamespace(message=SimpleNamespace(content="Olá objeto!"))
        )
        res2 = await OllamaLLM(ollama_module=fake_mod_obj).generate("Oi")
        self.assertEqual(res2.text, "Olá objeto!")

    def test_choose_download_model_dict_and_object_list(self) -> None:
        self.assertEqual(select_model_name(16.0), "llama3.1")
        self.assertEqual(select_model_name(4.0), "gemma2:2b")

        pulled: list[str] = []
        fake_psutil_low = SimpleNamespace(virtual_memory=lambda: SimpleNamespace(total=4 * 1024**3))
        fake_ollama_obj = SimpleNamespace(
            list=lambda: SimpleNamespace(models=[SimpleNamespace(model="llama3.1:latest")]),
            pull=lambda name: pulled.append(name),
        )
        chosen = choose_download_model(ollama_module=fake_ollama_obj, psutil_module=fake_psutil_low)
        self.assertEqual(chosen, "gemma2:2b")
        self.assertEqual(pulled, ["gemma2:2b"])

        pulled.clear()
        fake_psutil_high = SimpleNamespace(virtual_memory=lambda: SimpleNamespace(total=16 * 1024**3))
        fake_ollama_dict = SimpleNamespace(
            list=lambda: {"models": [{"model": "llama3.1:latest"}]},
            pull=lambda name: pulled.append(name),
        )
        chosen2 = choose_download_model(ollama_module=fake_ollama_dict, psutil_module=fake_psutil_high)
        self.assertEqual(chosen2, "llama3.1")
        self.assertEqual(pulled, [])

    async def test_fallback_llm_recovers_from_primary_failure(self) -> None:
        primary = _DummyLLM("groq", exc=RuntimeError("timeout"))
        backup = _DummyLLM("ollama", response_text="Resposta do backup.")
        fb = FallbackLLM([primary, backup])

        res = await fb.generate("Pergunta")
        self.assertEqual(res.provider, "ollama")
        self.assertEqual(res.text, "Resposta do backup.")
        self.assertTrue(res.used_fallback)


class TTSAndOrchestratorTests(unittest.IsolatedAsyncioTestCase):
    async def test_kokoro_concatenates_multiple_segments_without_overwriting(self) -> None:
        def _fake_pipe(text: str, voice: str, speed: float):
            yield ("seg1", "p1", np.full(2400, 0.25, dtype=np.float32))
            yield ("seg2", "p2", np.full(4800, -0.25, dtype=np.float32))

        provider = KokoroTTSProvider(pipeline_instance=_fake_pipe, sample_rate=24000)
        res = await provider.synthesize("Primeira frase. Segunda frase.")

        with wave.open(io.BytesIO(res.wav_bytes), "rb") as wav_file:
            # 2400 + 4800 = 7200 frames (se sobrescrevesse, teria apenas 4800)
            self.assertEqual(wav_file.getnframes(), 7200)
            self.assertEqual(wav_file.getframerate(), 24000)
            self.assertEqual(wav_file.getsampwidth(), 2)

    async def test_edge_tts_rejects_empty_text_and_empty_stream(self) -> None:
        class _EmptyCommunicate:
            def __init__(self, **kwargs: object) -> None:
                pass

            async def stream(self):
                if False:
                    yield {}

        provider = EdgeTTSProvider(communicate_factory=_EmptyCommunicate)
        with self.assertRaises(ValueError):
            await provider.synthesize("🤖✨ ***")

        with self.assertRaises(RuntimeError):
            await provider.synthesize("Olá mundo")

    async def test_orchestrator_silence_guard_skips_llm_and_tts(self) -> None:
        fake_whisper = SimpleNamespace(
            transcribe=lambda src, language, vad_filter: (
                [],
                SimpleNamespace(language="pt", language_probability=0.0),
            )
        )
        stt = WhisperSTT(model=fake_whisper)
        llm = _DummyLLM("groq", response_text="Não deveria rodar")
        tts = _DummyTTS()

        orchestrator = VoiceOrchestrator(stt=stt, llm=llm, tts=tts, web_mode="on")
        silent_wav = pcm_to_wav_bytes(b"\x00\x00" * 1600, sample_rate=16000)
        result = await orchestrator.process_audio_bytes(silent_wav)

        self.assertFalse(result.detected_speech)
        self.assertEqual(result.wav_bytes, b"")
        self.assertEqual(len(llm.calls), 0)
        self.assertEqual(len(tts.calls), 0)

    async def test_orchestrator_auto_web_routing_and_metrics_csv(self) -> None:
        responses = iter(["Por que o céu é azul?", "Como está o tempo hoje?"])

        def _fake_transcribe(src: object, language: str, vad_filter: bool):
            text = next(responses)
            return ([SimpleNamespace(text=text)], SimpleNamespace(language="pt", language_probability=0.99))

        stt = WhisperSTT(model=SimpleNamespace(transcribe=_fake_transcribe))
        llm = _DummyLLM("groq", response_text="Resposta curta e simpática.")
        tts = _DummyTTS()

        class _FakeDDGS:
            def __init__(self, timeout: float) -> None:
                pass

            def __enter__(self) -> "_FakeDDGS":
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def text(self, query: str, region: str, max_results: int) -> list[dict[str, str]]:
                return [{"body": "Céu limpo e 26 graus em Brasília."}]

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "metrics.csv"
            config = replace(PipelineConfig(), metrics_csv_path=csv_path)
            orchestrator = VoiceOrchestrator(
                stt=stt,
                llm=llm,
                tts=tts,
                config=config,
                searcher=WebSearcher(ddgs_factory=_FakeDDGS),
                web_mode="auto",
                save_metrics=True,
            )

            dummy_wav = pcm_to_wav_bytes(b"\x01\x00" * 1600, sample_rate=16000)

            # Turno 1: pergunta atemporal -> não deve disparar busca web
            turn1 = await orchestrator.process_audio_bytes(dummy_wav)
            self.assertTrue(turn1.detected_speech)
            self.assertFalse(turn1.web_triggered)
            self.assertEqual(turn1.web_context, "")
            self.assertGreater(len(turn1.wav_bytes), 44)

            # Turno 2: pergunta temporal -> deve disparar busca web
            turn2 = await orchestrator.process_audio_bytes(dummy_wav)
            self.assertTrue(turn2.detected_speech)
            self.assertTrue(turn2.web_triggered)
            self.assertIn("Brasília", turn2.web_context)

            with csv_path.open("r", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["web_triggered"], "False")
            self.assertEqual(rows[1]["web_triggered"], "True")


if __name__ == "__main__":
    unittest.main()
