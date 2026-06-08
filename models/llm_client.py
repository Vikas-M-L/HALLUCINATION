"""
Multi-provider LLM Client with Fallback Support
Supports: Ollama (local), OpenRouter, Groq, Gemini, DeepSeek
Each provider uses an OpenAI-compatible chat completions API.
"""

import time
from openai import OpenAI
import config


# ── Client singletons ─────────────────────────────────────────────────────────
_clients = {}

# Provider → (api_key, base_url) mapping
_PROVIDER_CONFIG = {
    "ollama":     lambda: ("ollama",                config.OLLAMA_BASE_URL),
    "groq":       lambda: (config.GROQ_API_KEY,     config.GROQ_BASE_URL),
    "openrouter": lambda: (config.OPENROUTER_API_KEY, config.OPENROUTER_BASE_URL),
    "gemini":     lambda: (config.GOOGLE_API_KEY,   config.GEMINI_BASE_URL),
    "deepseek":   lambda: (config.DEEPSEEK_API_KEY, config.DEEPSEEK_BASE_URL),
}


def _get_client(provider: str = None) -> OpenAI:
    """Create or return a cached OpenAI-compatible client for the given provider."""
    provider = provider or config.LLM_PROVIDER
    if provider not in _clients:
        if provider not in _PROVIDER_CONFIG:
            raise ValueError(f"Unknown LLM provider: {provider}. "
                             f"Supported: {list(_PROVIDER_CONFIG.keys())}")
        api_key, base_url = _PROVIDER_CONFIG[provider]()
        _clients[provider] = OpenAI(api_key=api_key, base_url=base_url)
    return _clients[provider]


def chat(
    prompt: str,
    model: str = None,
    system_prompt: str = "You are a helpful, factual assistant.",
    max_tokens: int = None,
    temperature: float = None,
    provider: str = None,
) -> str:
    """
    Send a chat completion request via OpenAI-compatible API.

    Args:
        prompt:        User message
        model:         Model name (defaults to config.LLM_MODEL)
        system_prompt: System message
        max_tokens:    Max generation tokens
        temperature:   Sampling temperature
        provider:      'ollama', 'openrouter', 'groq', 'gemini', or 'deepseek'

    Returns the assistant's reply as a string.
    """
    provider = provider or config.LLM_PROVIDER
    model = model or config.LLM_MODEL
    max_tokens = max_tokens or config.LLM_MAX_TOKENS
    temperature = temperature if temperature is not None else config.LLM_TEMPERATURE

    client = _get_client(provider)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]

    last_error = None
    for attempt in range(config.LLM_RETRY_ATTEMPTS):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            last_error = e
            wait = 2 ** attempt
            time.sleep(wait)

    raise RuntimeError(f"LLM call failed after {config.LLM_RETRY_ATTEMPTS} attempts: {last_error}")


def chat_with_fallback(
    prompt: str,
    primary_provider: str,
    primary_model: str,
    fallback_provider: str,
    fallback_model: str,
    system_prompt: str = "You are a helpful, factual assistant.",
    max_tokens: int = None,
    temperature: float = None,
) -> str:
    """
    Try primary provider first; if it fails, automatically switch to fallback.

    Returns the assistant's reply as a string.
    """
    try:
        return chat(
            prompt=prompt,
            model=primary_model,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            provider=primary_provider,
        )
    except Exception as primary_err:
        print(f"[LLM] Primary ({primary_provider}/{primary_model}) failed: {primary_err}")
        print(f"[LLM] Switching to fallback: {fallback_provider}/{fallback_model}")
        return chat(
            prompt=prompt,
            model=fallback_model,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            provider=fallback_provider,
        )
