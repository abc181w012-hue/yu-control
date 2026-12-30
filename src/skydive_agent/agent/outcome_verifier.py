"""Gate 2 — Unified Observation / ActionExpectation / OutcomeVerifier protocol.

Incorporates findings from Outcome-Lab (256 controlled steps across Calculator, Paint,
Charmap, WinRAR): pure change detection (pixel/UIA diff) cannot separate `success`
from `unexpected` (AUC=0.461). Verification MUST align action-conditioned expected
postconditions against observed UIA/window/ROI semantics and enforce non-idempotent
no-blind-retry guards.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import time
from typing import Any, Iterable


class OutcomeVerdict(str, Enum):
    SUCCESS = "success"
    NO_EFFECT = "no_effect"
    UNEXPECTED = "unexpected"


class RetryPolicy(str, Enum):
    IDEMPOTENT_SAFE = "idempotent_safe"
    NON_IDEMPOTENT_NO_BLIND_RETRY = "non_idempotent_no_blind_retry"


DEFAULT_ERROR_KEYWORDS: tuple[str, ...] = (
    "除数不能为零",
    "cannot divide by zero",
    "无法",
    "错误",
    "拒绝访问",
    "access denied",
    "error",
    "failed",
    "exception",
)


@dataclass(frozen=True)
class ObservationSnapshot:
    """Fresh, identity-bound desktop observation snapshot."""

    observation_id: str
    captured_monotonic_ms: float = field(default_factory=lambda: time.monotonic() * 1000.0)
    ttl_ms: float = 3_000.0
    hwnd: int = 0
    process_name: str = ""
    window_title: str = ""
    dpi_scale: float = 1.0
    screen_topology_hash: str = ""
    uia_signature_hash: str = ""
    uia_texts: tuple[str, ...] = ()
    control_states: dict[str, str] = field(default_factory=dict)
    frame_hash: str = ""

    def content_digest(self) -> str:
        raw = "|".join(
            [
                str(self.hwnd),
                self.process_name.lower(),
                self.window_title,
                f"{self.dpi_scale:.3f}",
                self.screen_topology_hash,
                self.uia_signature_hash,
                "\x1f".join(self.uia_texts),
                self.frame_hash,
            ]
        )
        return hashlib.sha256(raw.encode("utf-8", errors="ignore")).hexdigest()[:16]


@dataclass(frozen=True)
class ActionExpectation:
    """Action-conditioned postcondition contract bound to an observation."""

    action_id: str
    observation_id: str
    target_hwnd: int = 0
    target_process: str = ""
    target_window_title: str = ""
    expected_uia_contains: tuple[str, ...] = ()
    expected_uia_absent: tuple[str, ...] = ()
    expected_window_title_contains: str = ""
    expected_control_states: dict[str, str] = field(default_factory=dict)
    allow_window_switch: bool = False
    forbidden_error_keywords: tuple[str, ...] = DEFAULT_ERROR_KEYWORDS
    retry_policy: RetryPolicy = RetryPolicy.NON_IDEMPOTENT_NO_BLIND_RETRY

    def has_explicit_postcondition(self) -> bool:
        return bool(
            self.expected_uia_contains
            or self.expected_uia_absent
            or self.expected_window_title_contains
            or self.expected_control_states
        )


@dataclass(frozen=True)
class FreshnessCheck:
    valid: bool
    reason: str = "ok"


@dataclass(frozen=True)
class OutcomeResult:
    verdict: OutcomeVerdict
    confidence: float
    can_auto_retry: bool
    stale_observation: bool
    reason: str
    evidence: dict[str, Any] = field(default_factory=dict)


class OutcomeVerifier:
    """Action-conditioned three-class desktop outcome verifier."""

    def __init__(
        self,
        *,
        significant_pixel_mean_abs: float = 0.5,
        significant_pixel_frac_gt10: float = 0.005,
    ) -> None:
        self.significant_pixel_mean_abs = float(significant_pixel_mean_abs)
        self.significant_pixel_frac_gt10 = float(significant_pixel_frac_gt10)

    def validate_observation_freshness(
        self,
        before: ObservationSnapshot,
        current: ObservationSnapshot,
        expectation: ActionExpectation,
        *,
        now_monotonic_ms: float | None = None,
    ) -> FreshnessCheck:
        now_ms = (time.monotonic() * 1000.0) if now_monotonic_ms is None else float(now_monotonic_ms)
        if expectation.observation_id and expectation.observation_id != before.observation_id:
            return FreshnessCheck(False, "observation_id_mismatch")
        age_ms = now_ms - before.captured_monotonic_ms
        if age_ms > before.ttl_ms:
            return FreshnessCheck(False, f"observation_expired:{age_ms:.1f}ms>{before.ttl_ms:.1f}ms")
        if expectation.target_hwnd and current.hwnd and current.hwnd != expectation.target_hwnd:
            return FreshnessCheck(False, f"target_hwnd_changed:{expectation.target_hwnd}->{current.hwnd}")
        if (
            expectation.target_process
            and current.process_name
            and current.process_name.lower() != expectation.target_process.lower()
        ):
            return FreshnessCheck(
                False,
                f"target_process_changed:{expectation.target_process}->{current.process_name}",
            )
        if before.screen_topology_hash and current.screen_topology_hash:
            if before.screen_topology_hash != current.screen_topology_hash:
                return FreshnessCheck(False, "screen_topology_changed")
        if abs(before.dpi_scale - current.dpi_scale) > 1e-3:
            return FreshnessCheck(False, f"dpi_scale_changed:{before.dpi_scale}->{current.dpi_scale}")
        return FreshnessCheck(True, "ok")

    def verify_action_outcome(
        self,
        before: ObservationSnapshot,
        after: ObservationSnapshot,
        expectation: ActionExpectation,
        *,
        pixel_changed: bool = False,
        pixel_mean_abs: float = 0.0,
        pixel_frac_gt10: float = 0.0,
    ) -> OutcomeResult:
        before_blob = "\n".join(before.uia_texts).lower()
        after_blob = "\n".join(after.uia_texts).lower()
        after_title_low = after.window_title.lower()

        uia_changed = (
            (bool(before.uia_signature_hash) and bool(after.uia_signature_hash) and before.uia_signature_hash != after.uia_signature_hash)
            or (before.uia_texts != after.uia_texts)
            or (before.control_states != after.control_states)
        )
        window_changed = (
            (before.hwnd != 0 and after.hwnd != 0 and before.hwnd != after.hwnd)
            or (bool(before.window_title) and bool(after.window_title) and before.window_title != after.window_title)
        )
        sig_pixel_changed = (
            pixel_changed
            or pixel_mean_abs > self.significant_pixel_mean_abs
            or pixel_frac_gt10 > self.significant_pixel_frac_gt10
        )

        # 1. Detect newly introduced error/warning text first -> always UNEXPECTED
        for kw in expectation.forbidden_error_keywords:
            kw_low = kw.lower()
            if kw_low and (kw_low in after_blob or kw_low in after_title_low):
                if kw_low not in before_blob and kw_low not in before.window_title.lower():
                    return OutcomeResult(
                        verdict=OutcomeVerdict.UNEXPECTED,
                        confidence=0.95,
                        can_auto_retry=False,
                        stale_observation=False,
                        reason=f"new_error_keyword_detected:{kw}",
                        evidence={
                            "keyword": kw,
                            "uia_changed": uia_changed,
                            "sig_pixel_changed": sig_pixel_changed,
                        },
                    )

        # 2. Unexpected focus/window steal when window switch was not expected
        if window_changed and not expectation.allow_window_switch and not expectation.expected_window_title_contains:
            return OutcomeResult(
                verdict=OutcomeVerdict.UNEXPECTED,
                confidence=0.90,
                can_auto_retry=False,
                stale_observation=False,
                reason=f"unexpected_window_change:{before.window_title!r}->{after.window_title!r}",
                evidence={
                    "before_hwnd": before.hwnd,
                    "after_hwnd": after.hwnd,
                },
            )

        # 3. Action-conditioned postcondition check (Outcome-Lab core principle)
        if expectation.has_explicit_postcondition():
            missing: list[str] = []
            for token in expectation.expected_uia_contains:
                if token.lower() not in after_blob:
                    missing.append(f"missing_text:{token}")
            for token in expectation.expected_uia_absent:
                if token.lower() in after_blob:
                    missing.append(f"unexpected_present:{token}")
            if expectation.expected_window_title_contains:
                if expectation.expected_window_title_contains.lower() not in after_title_low:
                    missing.append(f"window_title_mismatch:{expectation.expected_window_title_contains}")
            for k, expected_v in expectation.expected_control_states.items():
                actual_v = after.control_states.get(k)
                if actual_v != expected_v:
                    missing.append(f"state_mismatch:{k}={actual_v!r}!={expected_v!r}")

            if not missing:
                return OutcomeResult(
                    verdict=OutcomeVerdict.SUCCESS,
                    confidence=0.98,
                    can_auto_retry=False,
                    stale_observation=False,
                    reason="postcondition_satisfied",
                    evidence={
                        "uia_changed": uia_changed,
                        "sig_pixel_changed": sig_pixel_changed,
                    },
                )

            if uia_changed or window_changed or sig_pixel_changed:
                return OutcomeResult(
                    verdict=OutcomeVerdict.UNEXPECTED,
                    confidence=0.92,
                    can_auto_retry=False,
                    stale_observation=False,
                    reason="changed_but_postcondition_failed:" + ",".join(missing),
                    evidence={
                        "missing": missing,
                        "uia_changed": uia_changed,
                        "window_changed": window_changed,
                        "sig_pixel_changed": sig_pixel_changed,
                    },
                )

            can_retry = expectation.retry_policy == RetryPolicy.IDEMPOTENT_SAFE
            return OutcomeResult(
                verdict=OutcomeVerdict.NO_EFFECT,
                confidence=0.92,
                can_auto_retry=can_retry,
                stale_observation=False,
                reason="no_observable_change_and_postcondition_unmet",
                evidence={"missing": missing},
            )

        # 4. Conservative fallback when no explicit postcondition was supplied
        if not uia_changed and not window_changed and not sig_pixel_changed:
            can_retry = expectation.retry_policy == RetryPolicy.IDEMPOTENT_SAFE
            return OutcomeResult(
                verdict=OutcomeVerdict.NO_EFFECT,
                confidence=0.80,
                can_auto_retry=can_retry,
                stale_observation=False,
                reason="no_observable_change",
                evidence={"uia_changed": False, "sig_pixel_changed": False},
            )

        return OutcomeResult(
            verdict=OutcomeVerdict.SUCCESS,
            confidence=0.55,
            can_auto_retry=False,
            stale_observation=False,
            reason="unconditioned_change_only",
            evidence={"uia_changed": uia_changed, "sig_pixel_changed": sig_pixel_changed},
        )

    def evaluate_labeled_samples(
        self,
        samples: Iterable[tuple[ObservationSnapshot, ObservationSnapshot, ActionExpectation, str, float, float]],
    ) -> dict[str, Any]:
        """Offline benchmark evaluator (compatible with Outcome-Lab 3-class labels)."""
        total = 0
        correct = 0
        unexpected_total = 0
        unexpected_as_success = 0
        confusion: dict[str, dict[str, int]] = {}
        for before, after, exp, gold, p_mean, p_frac in samples:
            res = self.verify_action_outcome(
                before,
                after,
                exp,
                pixel_mean_abs=p_mean,
                pixel_frac_gt10=p_frac,
            )
            pred = res.verdict.value
            total += 1
            if pred == gold:
                correct += 1
            if gold == OutcomeVerdict.UNEXPECTED.value:
                unexpected_total += 1
                if pred == OutcomeVerdict.SUCCESS.value:
                    unexpected_as_success += 1
            confusion.setdefault(gold, {})[pred] = confusion.setdefault(gold, {}).get(pred, 0) + 1
        return {
            "total": total,
            "correct": correct,
            "accuracy": round(correct / total, 4) if total else 0.0,
            "unexpected_total": unexpected_total,
            "unexpected_as_success": unexpected_as_success,
            "unexpected_false_accept_rate": round(unexpected_as_success / unexpected_total, 4)
            if unexpected_total
            else 0.0,
            "confusion": confusion,
        }


class ExecutionStage(str, Enum):
    """Explicit separation between action dispatch (EXECUTED) and postcondition proof (VERIFIED)."""

    EXECUTED = "executed"
    VERIFIED = "verified"


@dataclass(frozen=True)
class ScrollPanelResult:
    moved: bool
    stage: ExecutionStage
    should_retarget_once: bool
    reason: str


class ScrollPanelVerifier:
    """Panel-bound scroll verifier with single-retarget guard (no infinite blind scroll loops)."""

    def __init__(self, *, min_pixel_delta: float = 0.015) -> None:
        self.min_pixel_delta = float(min_pixel_delta)

    def verify_scroll(
        self,
        *,
        panel_id: str,
        before_panel_hash: str,
        after_panel_hash: str,
        pixel_mean_abs: float = 0.0,
        attempt: int = 1,
    ) -> ScrollPanelResult:
        moved = (
            (bool(before_panel_hash) and bool(after_panel_hash) and before_panel_hash != after_panel_hash)
            or pixel_mean_abs >= self.min_pixel_delta
        )
        if moved:
            return ScrollPanelResult(
                moved=True,
                stage=ExecutionStage.VERIFIED,
                should_retarget_once=False,
                reason=f"panel_scrolled:{panel_id}",
            )
        retarget = attempt <= 1
        return ScrollPanelResult(
            moved=False,
            stage=ExecutionStage.EXECUTED,
            should_retarget_once=retarget,
            reason=f"panel_scroll_no_movement:{panel_id}:attempt={attempt}",
        )


@dataclass(frozen=True)
class DelayedToggleResult:
    stage: ExecutionStage
    verdict: OutcomeVerdict
    settled_after_recheck: bool
    reason: str


class DelayedToggleSettlement:
    """Separates Executed vs Verified for slow UI toggles with bounded delayed re-observation."""

    def __init__(self, verifier: OutcomeVerifier | None = None) -> None:
        self.verifier = verifier or OutcomeVerifier()

    def settle(
        self,
        before: ObservationSnapshot,
        immediate_after: ObservationSnapshot,
        delayed_after: ObservationSnapshot | None,
        expectation: ActionExpectation,
    ) -> DelayedToggleResult:
        first = self.verifier.verify_action_outcome(before, immediate_after, expectation)
        if first.verdict == OutcomeVerdict.SUCCESS:
            return DelayedToggleResult(
                stage=ExecutionStage.VERIFIED,
                verdict=OutcomeVerdict.SUCCESS,
                settled_after_recheck=False,
                reason=first.reason,
            )
        if first.verdict == OutcomeVerdict.UNEXPECTED:
            return DelayedToggleResult(
                stage=ExecutionStage.VERIFIED,
                verdict=OutcomeVerdict.UNEXPECTED,
                settled_after_recheck=False,
                reason=first.reason,
            )
        if delayed_after is None:
            return DelayedToggleResult(
                stage=ExecutionStage.EXECUTED,
                verdict=OutcomeVerdict.NO_EFFECT,
                settled_after_recheck=False,
                reason="awaiting_delayed_settlement",
            )
        second = self.verifier.verify_action_outcome(before, delayed_after, expectation)
        return DelayedToggleResult(
            stage=ExecutionStage.VERIFIED if second.verdict != OutcomeVerdict.NO_EFFECT else ExecutionStage.EXECUTED,
            verdict=second.verdict,
            settled_after_recheck=second.verdict == OutcomeVerdict.SUCCESS,
            reason=second.reason,
        )
