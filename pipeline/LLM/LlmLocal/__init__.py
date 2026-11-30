"""Provedores de LLM local (Ollama) e seleção dinâmica por RAM."""

from pipeline.LLM.LlmLocal.llmChoosingRAM import choose_download_model, select_model_name
from pipeline.LLM.LlmLocal.llmLocal import OllamaLLM

__all__ = ["OllamaLLM", "choose_download_model", "select_model_name"]
