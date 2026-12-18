"""Practical operational use cases for ``rl-memory-forager``."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any

from ._common import build_deterministic_foraging_policy, validate_action_policy
from .adaptive_support_grpo_calibration import (
    DEFAULT_SUPPORT_SPECS,
    SupportDeskDataset,
    SupportRoutingSpec,
    USE_CASE_SLUG as ADAPTIVE_SUPPORT_SLUG,
    USE_CASE_SUMMARY as ADAPTIVE_SUPPORT_SUMMARY,
    USE_CASE_TITLE as ADAPTIVE_SUPPORT_TITLE,
    build_support_desk_dataset,
    evaluate_support_desk_routing,
    run_adaptive_support_grpo_calibration,
    train_adaptive_support_policy,
)
from .compliance_audit_reward_shaping import (
    ComplianceAuditCase,
    RUBRIC_ORDER,
    USE_CASE_SLUG as COMPLIANCE_AUDIT_SLUG,
    USE_CASE_SUMMARY as COMPLIANCE_AUDIT_SUMMARY,
    USE_CASE_TITLE as COMPLIANCE_AUDIT_TITLE,
    build_compliance_audit_transcript,
    execute_compliance_audit_trajectories,
    run_compliance_audit_reward_shaping,
)
from .incident_postmortem_foraging import (
    IncidentPostmortemQuery,
    USE_CASE_SLUG as INCIDENT_POSTMORTEM_SLUG,
    USE_CASE_SUMMARY as INCIDENT_POSTMORTEM_SUMMARY,
    USE_CASE_TITLE as INCIDENT_POSTMORTEM_TITLE,
    build_incident_postmortem_log,
    build_postmortem_foraging_policy,
    run_incident_postmortem_foraging,
)

_REGISTERED_SLUGS: tuple[str, ...] = (
    INCIDENT_POSTMORTEM_SLUG,
    COMPLIANCE_AUDIT_SLUG,
    ADAPTIVE_SUPPORT_SLUG,
)

USE_CASE_REGISTRY: tuple[Mapping[str, str], ...] = (
    MappingProxyType(
        {
            "slug": INCIDENT_POSTMORTEM_SLUG,
            "title": INCIDENT_POSTMORTEM_TITLE,
            "summary": INCIDENT_POSTMORTEM_SUMMARY,
            "module": f"use_cases/{INCIDENT_POSTMORTEM_SLUG}.py",
        }
    ),
    MappingProxyType(
        {
            "slug": COMPLIANCE_AUDIT_SLUG,
            "title": COMPLIANCE_AUDIT_TITLE,
            "summary": COMPLIANCE_AUDIT_SUMMARY,
            "module": f"use_cases/{COMPLIANCE_AUDIT_SLUG}.py",
        }
    ),
    MappingProxyType(
        {
            "slug": ADAPTIVE_SUPPORT_SLUG,
            "title": ADAPTIVE_SUPPORT_TITLE,
            "summary": ADAPTIVE_SUPPORT_SUMMARY,
            "module": f"use_cases/{ADAPTIVE_SUPPORT_SLUG}.py",
        }
    ),
)

RUNNERS: Mapping[str, Callable[..., dict[str, Any]]] = MappingProxyType(
    {
        INCIDENT_POSTMORTEM_SLUG: run_incident_postmortem_foraging,
        COMPLIANCE_AUDIT_SLUG: run_compliance_audit_reward_shaping,
        ADAPTIVE_SUPPORT_SLUG: run_adaptive_support_grpo_calibration,
    }
)


def run_all_use_cases(
    *,
    seed: int = 42,
    case: str | None = None,
) -> dict[str, Any]:
    """Execute all registered use cases (or a single named case) and return structured results."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an int, got {type(seed).__name__}")
    if case is not None:
        if not isinstance(case, str) or case not in RUNNERS:
            valid = ", ".join(_REGISTERED_SLUGS)
            raise ValueError(f"Unknown use case {case!r}; expected one of: {valid}")
        selected_slugs: tuple[str, ...] = (case,)
    else:
        selected_slugs = _REGISTERED_SLUGS

    outputs: list[dict[str, Any]] = []
    for slug in selected_slugs:
        if slug == ADAPTIVE_SUPPORT_SLUG:
            outputs.append(run_adaptive_support_grpo_calibration(seed=seed))
        else:
            outputs.append(RUNNERS[slug]())

    return {"use_cases": outputs}


__all__ = [
    "ADAPTIVE_SUPPORT_SLUG",
    "ADAPTIVE_SUPPORT_SUMMARY",
    "ADAPTIVE_SUPPORT_TITLE",
    "COMPLIANCE_AUDIT_SLUG",
    "COMPLIANCE_AUDIT_SUMMARY",
    "COMPLIANCE_AUDIT_TITLE",
    "ComplianceAuditCase",
    "DEFAULT_SUPPORT_SPECS",
    "INCIDENT_POSTMORTEM_SLUG",
    "INCIDENT_POSTMORTEM_SUMMARY",
    "INCIDENT_POSTMORTEM_TITLE",
    "IncidentPostmortemQuery",
    "RUBRIC_ORDER",
    "RUNNERS",
    "SupportDeskDataset",
    "SupportRoutingSpec",
    "USE_CASE_REGISTRY",
    "build_compliance_audit_transcript",
    "build_deterministic_foraging_policy",
    "build_incident_postmortem_log",
    "build_postmortem_foraging_policy",
    "build_support_desk_dataset",
    "evaluate_support_desk_routing",
    "execute_compliance_audit_trajectories",
    "run_adaptive_support_grpo_calibration",
    "run_all_use_cases",
    "run_compliance_audit_reward_shaping",
    "run_incident_postmortem_foraging",
    "train_adaptive_support_policy",
    "validate_action_policy",
]
