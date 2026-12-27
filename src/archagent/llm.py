"""Centralized local-only Ollama LLM & embedding factories with JSON-repair safeguard."""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama, OllamaEmbeddings
from pydantic import BaseModel

from archagent.config import Settings, get_settings


def create_chat_llm(
    settings: Settings | None = None,
    model_override: str | None = None,
    temperature: float | None = None,
) -> ChatOllama:
    """Create a local ChatOllama instance targeting localhost only."""
    cfg = settings or get_settings()
    return ChatOllama(
        base_url=cfg.ollama_base_url,
        model=model_override or cfg.llm_model,
        temperature=cfg.llm_temperature if temperature is None else temperature,
        num_ctx=cfg.llm_num_ctx,
    )


def create_embeddings(settings: Settings | None = None) -> OllamaEmbeddings:
    """Create local OllamaEmbeddings using nomic-embed-text."""
    cfg = settings or get_settings()
    return OllamaEmbeddings(
        base_url=cfg.ollama_base_url,
        model=cfg.embed_model,
    )


def invoke_structured_with_retry[T: BaseModel](
    llm: ChatOllama,
    schema: type[T],
    system_prompt: str,
    user_prompt: str,
    max_attempts: int = 2,
) -> tuple[T | None, str | None]:
    """Invoke ChatOllama structured output with one automatic repair retry."""
    structured = llm.with_structured_output(schema)
    last_error: str | None = None

    for attempt in range(max_attempts):
        prompt = user_prompt
        if attempt > 0 and last_error:
            prompt = (
                f"{user_prompt}\n\n"
                f"IMPORTANT: Your previous response failed schema validation with error:\n{last_error}\n"
                "Return ONLY valid JSON strictly matching every field name and allowed literal value."
            )
        try:
            result = structured.invoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=prompt),
                ]
            )
            if isinstance(result, schema):
                return result, None
            if isinstance(result, dict):
                return schema.model_validate(result), None
            last_error = f"Unexpected response type: {type(result).__name__}"
        except Exception as exc:
            last_error = str(exc)

    return None, last_error
