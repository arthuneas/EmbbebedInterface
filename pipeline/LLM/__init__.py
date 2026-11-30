"""Camada de modelos de linguagem (nuvem e local), busca web e fallback."""

from pipeline.LLM.base import FallbackLLM, LLMProvider, LLMResponse, build_user_message
from pipeline.LLM.LlmCloud.llmGemini import GeminiLLM
from pipeline.LLM.LlmCloud.llmGroq import GroqLLM
from pipeline.LLM.LlmLocal.llmChoosingRAM import choose_download_model, select_model_name
from pipeline.LLM.LlmLocal.llmLocal import OllamaLLM
from pipeline.LLM.web_search import WebSearcher, WebSearchResult, needs_web_search

__all__ = [
    "FallbackLLM",
    "GeminiLLM",
    "GroqLLM",
    "LLMProvider",
    "LLMResponse",
    "OllamaLLM",
    "WebSearcher",
    "WebSearchResult",
    "build_user_message",
    "choose_download_model",
    "needs_web_search",
    "select_model_name",
]
