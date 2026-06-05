import time
from openai import OpenAI
import config


_client = None


def _get_client() -> OpenAI:
    """Create OpenAI-compatible client for either Ollama (local) or OpenRouter (cloud)."""
    global _client
    if _client is None:
        if config.LLM_PROVIDER == "ollama":
            _client = OpenAI(
                api_key="ollama",  # Ollama doesn't require a real key
                base_url=config.OLLAMA_BASE_URL,
            )
        else:
            _client = OpenAI(
                api_key=config.OPENROUTER_API_KEY,
                base_url=config.OPENROUTER_BASE_URL,
            )
    return _client


def chat(
    prompt: str,
    model: str = None,
    system_prompt: str = "You are a helpful, factual assistant.",
    max_tokens: int = None,
    temperature: float = None,
) -> str:
    """
    Send a chat completion request via OpenAI-compatible API.
    Supports both local Ollama and cloud OpenRouter backends.
    Returns the assistant's reply as a string.
    Retries up to config.LLM_RETRY_ATTEMPTS times on failure.
    """
    model = model or config.LLM_MODEL
    max_tokens = max_tokens or config.LLM_MAX_TOKENS
    temperature = temperature if temperature is not None else config.LLM_TEMPERATURE

    client = _get_client()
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
