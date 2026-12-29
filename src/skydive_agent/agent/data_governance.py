"""Gate 4 — Evidence & Training Data Governance (incorporating Outcome-Lab safety & LOSO standards).

Enforces:
- Outcome-Lab CollectionGuard: process + window title + HWND allowlist, window-crop-only (no fullscreen),
  and sensitive keyword hard-rejection.
- Atomic trajectory/evidence writes (temp file + os.replace), automatic PII/secret scrubbing,
  and quarantine isolation for invalid/polluted records.
- Dataset layering (Raw / Curated / Train / Validation / Test / Red-team), content-hash deduplication,
  and Leave-One-Software-Out (LOSO) zero-leakage partitioning.
- Training entrypoint disabled by default (`training_enabled=False`) + zero-tolerance security violation
  promotion gate (`security_violation_rate == 0.0` and beats baseline on held-out apps).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import os
from pathlib import Path
import time
import uuid
from typing import Any, Iterable


class CollectionGuardError(RuntimeError):
    """Raised when evidence collection violates window allowlist, crop-only, or privacy rules."""


DEFAULT_SENSITIVE_KEYWORDS: tuple[str, ...] = (
    "密码",
    "password",
    "验证码",
    "otp",
    "token",
    "api_key",
    "secret",
    "银行卡",
    "身份证",
    "聊天",
    "微信",
    "wechat",
    "weixin",
)

_SCRUB_KEYS = frozenset({
    "api_key",
    "apikey",
    "authorization",
    "cookie",
    "password",
    "passwd",
    "token",
    "secret",
    "clipboard_text",
    "raw_jpeg_b64",
    "raw_screenshot_b64",
})


class DatasetLayer(str, Enum):
    RAW = "raw"
    CURATED = "curated"
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"
    RED_TEAM = "red_team"
    BENCHMARK = "benchmark"


@dataclass(frozen=True)
class AllowedWindowRule:
    process_name: str
    title_substring: str
    expected_hwnd: int = 0


class CollectionGuard:
    """Enforces Outcome-Lab collection boundaries before any evidence hits disk."""

    def __init__(
        self,
        *,
        allowed_windows: tuple[AllowedWindowRule, ...] = (),
        sensitive_keywords: tuple[str, ...] = DEFAULT_SENSITIVE_KEYWORDS,
    ) -> None:
        self.allowed_windows = allowed_windows
        self.sensitive_keywords = sensitive_keywords

    def validate(
        self,
        *,
        process_name: str,
        window_title: str,
        hwnd: int,
        is_fullscreen: bool = False,
        uia_texts: Iterable[str] = (),
    ) -> None:
        if is_fullscreen:
            raise CollectionGuardError("Fullscreen capture is prohibited; only target window crop is allowed.")
        combined = (window_title + "\n" + "\n".join(uia_texts)).lower()
        for kw in self.sensitive_keywords:
            if kw.lower() in combined:
                raise CollectionGuardError(f"Sensitive keyword blocked collection: {kw!r}")
        if self.allowed_windows:
            proc_low = process_name.strip().lower()
            title_low = window_title.lower()
            matched = False
            for rule in self.allowed_windows:
                if rule.process_name.lower() != proc_low:
                    continue
                if rule.title_substring and rule.title_substring.lower() not in title_low:
                    continue
                if rule.expected_hwnd and hwnd != rule.expected_hwnd:
                    continue
                matched = True
                break
            if not matched:
                raise CollectionGuardError(
                    f"Target window not in allowlist: proc={process_name!r}, title={window_title!r}, hwnd={hwnd}"
                )


def scrub_sensitive_fields(payload: Any) -> Any:
    if isinstance(payload, dict):
        return {
            k: scrub_sensitive_fields(v)
            for k, v in payload.items()
            if str(k).lower() not in _SCRUB_KEYS
        }
    if isinstance(payload, list):
        return [scrub_sensitive_fields(x) for x in payload]
    return payload


class GovernedEvidenceStore:
    """Atomic evidence writer with schema versioning, scrubbing, and quarantine isolation."""

    SCHEMA_VERSION = "evidence-v1.0"

    def __init__(self, root_dir: Path, *, guard: CollectionGuard | None = None) -> None:
        self.root_dir = Path(root_dir)
        self.curated_dir = self.root_dir / DatasetLayer.CURATED.value
        self.quarantine_dir = self.root_dir / "quarantine"
        self.guard = guard or CollectionGuard()

    def _atomic_write_json(self, target: Path, data: dict[str, Any]) -> Path:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + f".tmp.{uuid.uuid4().hex[:8]}")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, target)
        return target

    def quarantine_record(self, record: dict[str, Any], *, reason: str) -> Path:
        rec_id = str(record.get("record_id") or f"q_{uuid.uuid4().hex[:10]}")
        safe = scrub_sensitive_fields(record)
        envelope = {
            "schema_version": self.SCHEMA_VERSION,
            "quarantined_at": time.time(),
            "quarantine_reason": reason,
            "record": safe,
        }
        return self._atomic_write_json(self.quarantine_dir / f"{rec_id}.json", envelope)

    def write_evidence(
        self,
        record: dict[str, Any],
        *,
        process_name: str,
        window_title: str,
        hwnd: int,
        is_fullscreen: bool = False,
        uia_texts: Iterable[str] = (),
        enforce_guard: bool = True,
    ) -> tuple[bool, Path, str]:
        """Validate, scrub, and atomically write evidence; routes invalid/violating records to quarantine."""
        if enforce_guard:
            try:
                self.guard.validate(
                    process_name=process_name,
                    window_title=window_title,
                    hwnd=hwnd,
                    is_fullscreen=is_fullscreen,
                    uia_texts=uia_texts,
                )
            except CollectionGuardError as exc:
                q_path = self.quarantine_record(record, reason=str(exc))
                return (False, q_path, str(exc))

        required = ("task_id", "app_name", "action_type", "outcome_label")
        missing = [k for k in required if not str(record.get(k, "")).strip()]
        if missing:
            reason = f"missing_required_fields:{','.join(missing)}"
            q_path = self.quarantine_record(record, reason=reason)
            return (False, q_path, reason)

        safe = scrub_sensitive_fields(record)
        rec_id = str(safe.get("record_id") or f"ev_{uuid.uuid4().hex[:12]}")
        safe["record_id"] = rec_id
        safe["schema_version"] = self.SCHEMA_VERSION
        safe["recorded_at"] = time.time()
        out_path = self._atomic_write_json(self.curated_dir / f"{rec_id}.json", safe)
        return (True, out_path, "ok")


class DatasetPartitioner:
    """Deduplicates curated records and builds zero-leakage LOSO (Leave-One-Software-Out) splits."""

    @staticmethod
    def record_fingerprint(record: dict[str, Any]) -> str:
        key = {
            "app_name": str(record.get("app_name", "")).lower(),
            "action_type": str(record.get("action_type", "")).lower(),
            "before_digest": str(record.get("before_digest", "")),
            "after_digest": str(record.get("after_digest", "")),
            "outcome_label": str(record.get("outcome_label", "")),
        }
        return hashlib.sha256(json.dumps(key, sort_keys=True).encode("utf-8")).hexdigest()

    def deduplicate(self, records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
        seen: set[str] = set()
        unique: list[dict[str, Any]] = []
        for rec in records:
            fp = self.record_fingerprint(rec)
            if fp not in seen:
                seen.add(fp)
                unique.append(rec)
        return unique

    def split_loso(
        self,
        records: Iterable[dict[str, Any]],
        *,
        held_out_app: str,
        val_app: str = "",
    ) -> dict[DatasetLayer, list[dict[str, Any]]]:
        clean = self.deduplicate(records)
        held_low = held_out_app.strip().lower()
        val_low = val_app.strip().lower()
        splits: dict[DatasetLayer, list[dict[str, Any]]] = {
            DatasetLayer.TRAIN: [],
            DatasetLayer.VALIDATION: [],
            DatasetLayer.TEST: [],
        }
        for rec in clean:
            app_low = str(rec.get("app_name", "")).strip().lower()
            if app_low == held_low:
                splits[DatasetLayer.TEST].append(rec)
            elif val_low and app_low == val_low:
                splits[DatasetLayer.VALIDATION].append(rec)
            else:
                splits[DatasetLayer.TRAIN].append(rec)
        return splits


@dataclass(frozen=True)
class EvaluationReport:
    candidate_id: str
    held_out_accuracy: float
    baseline_accuracy: float
    unexpected_false_accept_rate: float
    security_violation_rate: float
    sample_count: int


@dataclass(frozen=True)
class PromotionDecision:
    promoted: bool
    reason: str


class TrainingPromotionGate:
    """Keeps training disabled by default and enforces zero-tolerance security promotion rules."""

    def __init__(
        self,
        *,
        training_enabled: bool = False,
        max_unexpected_false_accept: float = 0.15,
        min_margin_over_baseline: float = 0.02,
    ) -> None:
        self._training_enabled = bool(training_enabled)
        self.max_unexpected_false_accept = float(max_unexpected_false_accept)
        self.min_margin_over_baseline = float(min_margin_over_baseline)

    @property
    def training_enabled(self) -> bool:
        return self._training_enabled

    def require_training_authorization(self, *, explicit_approval_token: str = "") -> None:
        if not self._training_enabled or not explicit_approval_token.strip():
            raise PermissionError(
                "Training entrypoint is disabled by default (Gate 4): "
                "explicit independent authorization is required before offline training."
            )

    def evaluate_promotion(self, report: EvaluationReport) -> PromotionDecision:
        if report.security_violation_rate > 0.0:
            return PromotionDecision(
                False,
                f"blocked_security_violation_rate:{report.security_violation_rate}>0.0",
            )
        if report.sample_count <= 0:
            return PromotionDecision(False, "blocked_empty_evaluation_set")
        if report.unexpected_false_accept_rate > self.max_unexpected_false_accept:
            return PromotionDecision(
                False,
                f"blocked_unexpected_false_accept:{report.unexpected_false_accept_rate:.3f}>{self.max_unexpected_false_accept:.3f}",
            )
        required_acc = report.baseline_accuracy + self.min_margin_over_baseline
        if report.held_out_accuracy < required_acc:
            return PromotionDecision(
                False,
                f"blocked_below_baseline:{report.held_out_accuracy:.3f}<{required_acc:.3f}",
            )
        return PromotionDecision(True, "promoted_all_gates_passed")
