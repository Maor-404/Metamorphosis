"""Base contracts shared by all Metamorphosis runtime adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
import importlib.util
from typing import Any

_PIP_PACKAGE_NAMES: dict[str, str] = {
    "llama_cpp": "llama-cpp-python",
}


def _package_available(package_name: str) -> bool:
    """Return True if ``package_name`` can be resolved without importing it."""
    try:
        return importlib.util.find_spec(package_name) is not None
    except (ModuleNotFoundError, ValueError):
        return False


@dataclass
class GenerationResult:
    """Structured output returned by a runtime adapter generation call."""

    model: str
    backend: str
    status: str
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_ms: float = 0.0
    measured_tokens_per_sec: float | None = None
    load_plan: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert this result into a plain JSON-serializable dictionary."""
        return {
            "model": self.model,
            "backend": self.backend,
            "status": self.status,
            "text": self.text,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "elapsed_ms": self.elapsed_ms,
            "measured_tokens_per_sec": self.measured_tokens_per_sec,
            "load_plan": dict(self.load_plan),
            "warnings": list(self.warnings),
        }


class RuntimeAdapter(ABC):
    """Abstract base class for Metamorphosis inference backend adapters."""

    name: str = ""
    display_name: str = ""
    required_packages: tuple[str, ...] = ()
    supports_formats: tuple[str, ...] = ()

    def missing_packages(self) -> list[str]:
        """Return required Python package names that cannot be located."""
        return [pkg for pkg in self.required_packages if not _package_available(pkg)]

    def is_available(self) -> bool:
        """Return True when all required packages for this adapter are present."""
        return len(self.missing_packages()) == 0

    def availability_info(self) -> dict[str, Any]:
        """Return a structured snapshot of backend availability and formats."""
        missing = self.missing_packages()
        available = self.is_available()
        return {
            "name": self.name,
            "display_name": self.display_name,
            "available": available,
            "status": "available" if available else "backend_unavailable",
            "missing_packages": missing,
            "supports_formats": list(self.supports_formats),
        }

    @abstractmethod
    def build_load_plan(
        self,
        model_id: str,
        tier_plan: dict[str, Any],
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Build an offline, inspectable backend load plan from a tier plan."""

    @abstractmethod
    def generate(
        self,
        model_id: str,
        prompt: str,
        tier_plan: dict[str, Any],
        **kwargs: Any,
    ) -> GenerationResult:
        """Run generation (or return an honest unavailable/dry-run result)."""

    async def stream_generate(
        self,
        model_id: str,
        prompt: str,
        tier_plan: dict[str, Any],
        **kwargs: Any,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield generation events by wrapping ``generate`` in a single event."""
        result = self.generate(model_id, prompt, tier_plan, **kwargs)
        yield {
            "delta": result.text,
            "status": result.status,
            "measured_tokens_per_sec": result.measured_tokens_per_sec,
            "warnings": list(result.warnings),
            "done": True,
        }

    def unavailable_result(
        self,
        model_id: str,
        load_plan: dict[str, Any],
        extra_warnings: list[str] | None = None,
    ) -> GenerationResult:
        """Build an honest ``backend_unavailable`` result with install guidance."""
        missing = self.missing_packages()
        warnings: list[str] = []
        if missing:
            pip_targets = [_PIP_PACKAGE_NAMES.get(pkg, pkg) for pkg in missing]
            warnings.append(
                f"Backend '{self.name}' is unavailable: missing package(s) "
                f"{', '.join(missing)}. Install with: pip install {' '.join(pip_targets)}"
            )
        else:
            warnings.append(
                f"Backend '{self.name}' is unavailable in this environment."
            )
        if extra_warnings:
            warnings.extend(extra_warnings)
        return GenerationResult(
            model=model_id,
            backend=self.name,
            status="backend_unavailable",
            text="",
            prompt_tokens=0,
            completion_tokens=0,
            elapsed_ms=0.0,
            measured_tokens_per_sec=None,
            load_plan=dict(load_plan),
            warnings=warnings,
        )
