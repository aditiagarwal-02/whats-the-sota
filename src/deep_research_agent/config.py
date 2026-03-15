from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from openai import OpenAI


@dataclass
class LLMConfig:
    model: str = os.getenv("LLM_MODEL", "llama3.1")
    base_url: Optional[str] = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
    api_key: str = os.getenv("LLM_API_KEY", "ollama")
    temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.2"))
    max_tokens: int = int(os.getenv("LLM_MAX_TOKENS", "4096"))


@dataclass
class EmbeddingConfig:
    model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large")
    base_url: Optional[str] = os.getenv("EMBEDDING_BASE_URL") or os.getenv("OPENAI_BASE_URL")
    api_key: str = os.getenv("EMBEDDING_API_KEY") or os.getenv("OPENAI_API_KEY", "")


def create_llm_client(cfg: Optional[LLMConfig] = None) -> OpenAI:
    cfg = cfg or LLMConfig()
    return OpenAI(api_key=cfg.api_key, base_url=cfg.base_url)


def create_embedding_client(cfg: Optional[EmbeddingConfig] = None) -> OpenAI:
    """
    Returns an OpenAI-compatible client for embeddings.
    """
    cfg = cfg or EmbeddingConfig()
    kwargs = {"api_key": cfg.api_key}
    if cfg.base_url:
        kwargs["base_url"] = cfg.base_url
    return OpenAI(**kwargs)

