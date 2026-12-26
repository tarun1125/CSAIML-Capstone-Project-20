"""Ask a hosted model (Groq or Gemini) for a query, with a backup when one is busy.

    HOSTED_MODELS=groq:openai/gpt-oss-120b,gemini:gemini-3.8-flash   # main first, then backups
    GROQ_API_KEY=...  GEMINI_API_KEY=...                             # only for the providers listed

Both accept OpenAI-style requests, so one client serves both. This is not the call
behind the published gpt-4o numbers (aoai_client.py); its accuracy must be measured
separately.

The backup is used only when a model is out of quota, unreachable or down. A wrong
key or model name is raised instead, so a bad setting is not hidden by the backup.
"""

import logging
from dataclasses import dataclass

from nl2mongo.fine_tuning.generation_utils import clean

log = logging.getLogger("rag.hosted_client")

PROVIDERS = {
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key": "GROQ_API_KEY"},
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/", "key": "GEMINI_API_KEY"},
}
TEMPERATURE = 0.0
SEED = 42
# A query needs about 82 tokens. The rest is room for models that think first.
MAX_TOKENS = 1024
TIMEOUT_S = 30


class ModelsUnavailable(RuntimeError):
    """Every configured model is out of quota, unreachable or down."""


@dataclass(frozen=True)
class HostedModel:
    provider: str
    model: str

    @property
    def name(self) -> str:
        return f"{self.provider}:{self.model}"


def parse_models(text: str) -> list[HostedModel]:
    models = []
    for item in filter(None, (part.strip() for part in text.split(","))):
        provider, _, model = item.partition(":")
        if provider not in PROVIDERS or not model:
            raise ValueError(f"HOSTED_MODELS: {item!r} is not provider:model, with provider one of {sorted(PROVIDERS)}")
        models.append(HostedModel(provider, model))
    if not models:
        raise ValueError("HOSTED_MODELS is not set, for example groq:openai/gpt-oss-120b")
    return models


def request_options(m: HostedModel) -> dict:
    """What differs between models: how to keep thinking short, and whether a seed is accepted."""
    if m.provider == "gemini":
        # Gemini 3 and 4 cannot turn thinking off. Its docs do not say that seed is supported.
        return {"reasoning_effort": "low"}
    options = {"seed": SEED}
    if m.model.startswith("openai/gpt-oss"):
        options["reasoning_effort"] = "low"
    elif m.model.startswith("qwen/"):
        options["reasoning_effort"] = "none"
    return options  # other Groq models do not think, and reject the setting


class HostedClient:
    def __init__(self, models: list[HostedModel], env: dict, make_client=None):
        if make_client is None:
            from openai import OpenAI as make_client  # noqa: PLC0415
        missing = sorted({PROVIDERS[m.provider]["key"] for m in models} - {k for k, v in env.items() if v})
        if missing:
            raise RuntimeError(f"hosted model keys missing: {missing}")
        self.models = models
        # No automatic retries: they would spend a small free quota, and the backup is faster.
        self._clients = {p: make_client(base_url=PROVIDERS[p]["base_url"], api_key=env[PROVIDERS[p]["key"]],
                                        max_retries=0, timeout=TIMEOUT_S)
                         for p in {m.provider for m in models}}

    def complete(self, system_prompt: str, question: str) -> dict:
        """The cleaned query, and which model wrote it."""
        from openai import APIConnectionError, InternalServerError, RateLimitError  # noqa: PLC0415

        reason = None
        for m in self.models:
            try:
                r = self._clients[m.provider].chat.completions.create(
                    model=m.model,
                    messages=[{"role": "system", "content": system_prompt},
                              {"role": "user", "content": question}],
                    temperature=TEMPERATURE, max_completion_tokens=MAX_TOKENS, **request_options(m),
                )
            except (RateLimitError, APIConnectionError, InternalServerError) as exc:  # a timeout is a connection error
                log.warning("%s unavailable: %s", m.name, type(exc).__name__)
                reason = exc
                continue
            raw = r.choices[0].message.content or ""
            return {
                "generated_query": clean(raw),
                "raw_output": raw,
                "finish_reason": r.choices[0].finish_reason,
                "model": m.name,
                "prompt_tokens": r.usage.prompt_tokens if r.usage else None,
                "completion_tokens": r.usage.completion_tokens if r.usage else None,
            }
        raise ModelsUnavailable("all configured models are busy or out of quota") from reason
