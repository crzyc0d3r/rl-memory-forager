"""Shared validation helpers and canonical deterministic reference policy for ``use_cases``."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from rl_memory_forager import (
    ActionPolicy,
    ForagingEnvironment,
    RewardConfig,
    Utterance,
)


def require_int(
    value: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Validate that ``value`` is a non-bool integer within optional bounds."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}")
    return value


def require_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    min_exclusive: bool = False,
) -> float:
    """Validate that ``value`` is a finite non-bool real number within optional bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None:
        if min_exclusive and fval <= min_value:
            raise ValueError(f"{name} must be > {min_value}, got {fval}")
        if not min_exclusive and fval < min_value:
            raise ValueError(f"{name} must be >= {min_value}, got {fval}")
    if max_value is not None and fval > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {fval}")
    return fval


def require_nonempty_str(value: Any, name: str) -> str:
    """Validate that ``value`` is a non-empty string and return its stripped form."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{name} must be a non-empty string")
    return stripped


def require_sequence_not_str_mapping(
    value: Any,
    name: str,
    *,
    allow_empty: bool = False,
) -> Sequence[Any]:
    """Validate that ``value`` is a Sequence (excluding str/bytes/bytearray/Mapping)."""
    if isinstance(value, (str, bytes, bytearray, Mapping)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a non-string, non-mapping Sequence")
    if not allow_empty and len(value) == 0:
        raise ValueError(f"{name} must not be empty")
    return value


def clamp01(value: float) -> float:
    """Clamp a float into ``[0.0, 1.0]``."""
    return min(1.0, max(0.0, value))


MAX_REWARD_MAGNITUDE: float = 1e6
MAX_POLICY_WEIGHT_MAGNITUDE: float = 1e6
MAX_LEARNING_RATE: float = 100.0
MAX_KL_BETA: float = 1e4


def validate_reward_config(
    reward_config: RewardConfig | None,
    *,
    default: RewardConfig | None = None,
) -> RewardConfig:
    """Validate a ``RewardConfig`` instance or return the default configuration."""
    if reward_config is None:
        return (
            default
            if default is not None
            else RewardConfig(lambda_1=0.40, lambda_2=0.20, lambda_3=0.30)
        )
    if not isinstance(reward_config, RewardConfig):
        raise TypeError(
            f"reward_config must be a RewardConfig or None, got {type(reward_config).__name__}"
        )
    l1 = require_finite_float(
        reward_config.lambda_1,
        "reward_config.lambda_1",
        min_value=0.0,
        max_value=MAX_REWARD_MAGNITUDE,
    )
    l2 = require_finite_float(
        reward_config.lambda_2,
        "reward_config.lambda_2",
        min_value=0.0,
        max_value=MAX_REWARD_MAGNITUDE,
    )
    l3 = require_finite_float(
        reward_config.lambda_3,
        "reward_config.lambda_3",
        min_value=0.0,
        max_value=MAX_REWARD_MAGNITUDE,
    )
    return RewardConfig(lambda_1=l1, lambda_2=l2, lambda_3=l3)


def _validate_weight_matrix(
    matrix: Any,
    name: str,
    expected_rows: int,
    expected_cols: int,
) -> list[list[float]]:
    rows = require_sequence_not_str_mapping(matrix, name)
    if len(rows) != expected_rows:
        raise ValueError(
            f"{name} must have {expected_rows} rows, got {len(rows)}"
        )
    cleaned: list[list[float]] = []
    for r_idx, row in enumerate(rows):
        row_seq = require_sequence_not_str_mapping(row, f"{name}[{r_idx}]")
        if len(row_seq) != expected_cols:
            raise ValueError(
                f"{name}[{r_idx}] must have {expected_cols} entries, got {len(row_seq)}"
            )
        cleaned.append(
            [
                require_finite_float(
                    val,
                    f"{name}[{r_idx}][{c_idx}]",
                    min_value=-MAX_POLICY_WEIGHT_MAGNITUDE,
                    max_value=MAX_POLICY_WEIGHT_MAGNITUDE,
                )
                for c_idx, val in enumerate(row_seq)
            ]
        )
    return cleaned


def validate_action_policy(policy: Any, name: str = "policy") -> ActionPolicy:
    """Validate ``ActionPolicy`` type, matrix shapes, and finite non-bool weights, returning a safe clone."""
    if not isinstance(policy, ActionPolicy):
        raise TypeError(f"{name} must be an ActionPolicy, got {type(policy).__name__}")
    action_w = _validate_weight_matrix(
        policy.action_weights,
        f"{name}.action_weights",
        ActionPolicy.NUM_ACTIONS,
        ForagingEnvironment.STATE_DIM,
    )
    query_w = _validate_weight_matrix(
        policy.query_weights,
        f"{name}.query_weights",
        ActionPolicy.NUM_QUERY_MODES,
        ForagingEnvironment.QUERY_DIM,
    )
    return ActionPolicy(action_weights=action_w, query_weights=query_w)


def build_deterministic_foraging_policy() -> ActionPolicy:
    """Return the shared hand-configured deterministic two-head ``ActionPolicy``.

    Maps ``ForagingEnvironment.extract_state_features()`` directly to structured
    ``<search>`` -> ``<memory>`` -> ``<answer>`` transitions and bridge-entity
    query reformulation without redundant loops.
    """
    action_weights = [
        # SEARCH: fire when n_s==0 (f1) or needs_next_hop (f4); avoid when unconsolidated (f2),
        # ready_to_answer (f3), redundant (f5), or on final turn (f9).
        [0.0, 6.0, -6.0, -8.0, 6.0, -4.0, 0.0, 0.0, 0.0, -10.0, -6.0, 1.0],
        # MEMORY: fire when unconsolidated hits exist (f2) or penultimate turn needs consolidation (f10).
        [-1.0, -6.0, 8.0, -6.0, -6.0, 0.0, 0.0, 0.0, 0.0, -10.0, 6.0, 0.0],
        # ANSWER: fire when target is consolidated in memory (f3), final turn urgency (f9), or stuck (f5).
        [-2.0, -8.0, -6.0, 10.0, -6.0, 4.0, 0.0, 1.0, 0.0, 12.0, -4.0, 0.0],
    ]
    query_weights = [
        [0.0, 0.0, -4.0, -4.0, -2.0, -4.0],  # mode 0: repeat_raw
        [2.0, 4.0, 4.0, 4.0, 2.0, 0.0],      # mode 1: bridge_forage
        [0.0, -2.0, 0.0, 0.0, 0.0, 2.0],     # mode 2: episode_forage
    ]
    return ActionPolicy(action_weights=action_weights, query_weights=query_weights)


def normalize_and_copy_turns(
    turns: Sequence[Utterance | tuple[str, str] | Mapping[str, Any]],
) -> list[Utterance | tuple[str, str]]:
    """Validate and defensively copy dialogue turns without mutating caller containers."""
    seq = require_sequence_not_str_mapping(turns, "turns")
    copied: list[Utterance | tuple[str, str]] = []
    for idx, item in enumerate(seq):
        if isinstance(item, Utterance):
            speaker = require_nonempty_str(item.speaker, f"turns[{idx}].speaker")
            text = require_nonempty_str(item.text, f"turns[{idx}].text")
            tid = require_int(item.turn_id, f"turns[{idx}].turn_id", min_value=0)
            copied.append(
                Utterance(turn_id=tid, speaker=speaker, text=text, is_boundary_duplicate=False)
            )
        elif isinstance(item, tuple) and len(item) == 2:
            speaker = require_nonempty_str(item[0], f"turns[{idx}][0]")
            text = require_nonempty_str(item[1], f"turns[{idx}][1]")
            copied.append((speaker, text))
        elif isinstance(item, Mapping):
            if "text" not in item:
                raise ValueError(f"turns[{idx}] mapping is missing required key 'text'")
            text = require_nonempty_str(item["text"], f"turns[{idx}]['text']")
            speaker = require_nonempty_str(
                item.get("speaker", "Speaker"), f"turns[{idx}]['speaker']"
            )
            raw_tid = item.get("turn_id", idx)
            tid = require_int(raw_tid, f"turns[{idx}]['turn_id']", min_value=0)
            copied.append(
                Utterance(turn_id=tid, speaker=speaker, text=text, is_boundary_duplicate=False)
            )
        else:
            raise TypeError(
                f"turns[{idx}] must be Utterance, (speaker, text) tuple, or mapping, "
                f"got {type(item).__name__}"
            )
    return copied
