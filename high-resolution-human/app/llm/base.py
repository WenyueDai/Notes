from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


@dataclass
class GenerationConfig:
    temperature: float = 0.7
    seed: int | None = None
    max_tokens: int = 800


@dataclass
class UsageLog:
    provider: str
    prompt_chars: int = 0
    completion_chars: int = 0
    last_seed: int | None = None
    calls: list[dict] = field(default_factory=list)


class LLMProvider(abc.ABC):
    """Layer 1. Any text-generation backend implements this interface.

    Concrete providers (real or mock) must never be imported by the
    person_model/calibration/evaluation layers directly -- those layers
    depend only on this abstraction, so a real provider (OpenAI, Anthropic,
    etc.) can be swapped in later without touching application logic.
    """

    name: str = "base"

    def __init__(self) -> None:
        self.usage = UsageLog(provider=self.name)

    @abc.abstractmethod
    def generate(self, prompt: str, config: GenerationConfig | None = None) -> str:
        ...

    @abc.abstractmethod
    def structured_generate(
        self, prompt: str, schema: type[T], config: GenerationConfig | None = None
    ) -> T:
        ...

    @abc.abstractmethod
    def embed(self, text: str) -> list[float]:
        ...

    def _log(self, prompt: str, completion: str, seed: int | None) -> None:
        self.usage.prompt_chars += len(prompt)
        self.usage.completion_chars += len(completion)
        self.usage.last_seed = seed
        self.usage.calls.append(
            {"prompt_len": len(prompt), "completion_len": len(completion), "seed": seed}
        )
