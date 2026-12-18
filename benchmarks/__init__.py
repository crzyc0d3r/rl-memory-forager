"""Offline performance and quality benchmarks for ``rl-memory-forager`` use cases."""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "benchmark_adaptive_support_grpo_calibration",
    "benchmark_compliance_audit_reward_shaping",
    "benchmark_incident_postmortem_foraging",
    "evaluate_compliance_rubric_oracle",
    "evaluate_postmortem_oracle",
    "evaluate_support_routing_oracle",
    "main",
    "run_all_benchmarks",
]

_EXPORTED_NAMES: frozenset[str] = frozenset(__all__)


def __getattr__(name: str) -> Any:
    if name in _EXPORTED_NAMES:
        module = import_module(".bench_use_cases", __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _EXPORTED_NAMES)
