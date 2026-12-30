"""Core data contracts for Heuristic Learning (HL) trials and traces."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

TrialKind = Literal["explore", "tune", "pivot", "compress"]
TrialStatus = Literal["kept", "rejected_golden", "baseline", "probe"]


@dataclass(frozen=True)
class Sample:
    """Single deterministic evaluation case supplied by a domain adapter."""

    sample_id: str
    obs: dict[str, Any]
    target: Any
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SampleOutcome:
    """Per-sample execution trace recorded for contrastive failure diagnosis."""

    sample_id: str
    passed: bool
    score: float
    prediction: Any
    target: Any
    diagnostics: dict[str, Any]
    latency_ms: float
    failure_tag: str | None = None
    obs_summary: dict[str, Any] = field(default_factory=dict)
    split: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SampleOutcome:
        payload = dict(data)
        payload.setdefault("split", None)
        return cls(**payload)


@dataclass(frozen=True)
class PolicyMetrics:
    """Static complexity and integrity metrics for a code policy."""

    bytes: int
    loc: int
    ast_nodes: int
    sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PolicyMetrics:
        return cls(**data)


@dataclass(frozen=True)
class TrialRecord:
    """Append-only ledger record for a single HL evaluation round."""

    trial_id: str
    timestamp_utc: str
    git_commit: str
    kind: TrialKind
    structure_tag: str
    hypothesis: str
    parent_id: str | None
    dev_score: float
    pass_rate: float
    n_samples: int
    golden_passed: int
    golden_total: int
    p95_latency_ms: float
    policy: PolicyMetrics
    is_new_best: bool
    status: TrialStatus
    dev_train_score: float | None = None
    dev_val_score: float | None = None
    overfit_gap: float | None = None
    split_regime: str = "iid"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrialRecord:
        payload = dict(data)
        payload["policy"] = PolicyMetrics.from_dict(payload["policy"])
        payload.setdefault("dev_train_score", None)
        payload.setdefault("dev_val_score", None)
        payload.setdefault("overfit_gap", None)
        payload.setdefault("split_regime", "iid")
        return cls(**payload)


@dataclass(frozen=True)
class EvalReport:
    """Full output of a single dev evaluation pass."""

    record: TrialRecord
    outcomes: list[SampleOutcome]
    golden_failures: list[SampleOutcome]
