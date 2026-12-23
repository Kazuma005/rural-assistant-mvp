"""
utils/llm.py

Factory function for creating the LLM client used by the agent.

The project uses `langchain_openai.ChatOpenAI`, which is compatible with
any OpenAI-compatible API endpoint (OpenAI itself, Azure OpenAI-compatible
gateways, local inference servers such as Ollama/vLLM/LM Studio that expose
an OpenAI-style API, etc.).

Configuration is read from environment variables (see .env.example):

    OPENAI_API_KEY   - API key for the LLM provider
    OPENAI_BASE_URL  - Base URL of the OpenAI-compatible endpoint (optional)
    MODEL_NAME        - Model name/id to use (optional, has a sane default)
    MODEL_TEMPERATURE - Sampling temperature (optional, has a sane default)
"""

from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# Load variables from a local .env file (if present) into the environment.
load_dotenv()

DEFAULT_MODEL_NAME: str = "gpt-4o-mini"
DEFAULT_TEMPERATURE: float = 0.2


def get_llm() -> ChatOpenAI:
    """
    Build and return a configured ChatOpenAI client.

    Returns:
        ChatOpenAI: A ready-to-use chat model instance. Tools are bound
        to it later by the agent (see agents/government_agent.py), not here,
        so that this factory stays reusable for any future agent.
    """
    api_key: str | None = os.getenv("OPENAI_API_KEY")
    base_url: str | None = os.getenv("OPENAI_BASE_URL") or None
    model_name: str = os.getenv("MODEL_NAME", DEFAULT_MODEL_NAME)
    temperature: float = float(os.getenv("MODEL_TEMPERATURE", DEFAULT_TEMPERATURE))

    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Copy .env.example to .env and fill in "
            "your API key before running the app."
        )

    llm = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        api_key=api_key,
        base_url=base_url,
    )
    return llm
