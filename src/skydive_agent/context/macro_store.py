"""Local replayable Skill Engine (upgraded from MacroStore for LL-0.9 Phase 4 P1).

Compiles verified desktop executions into reusable skills with:
- Application identity & preconditions (window/app & frame layout checks)
- Strict anti-blind-coordinate replay guard (rejects raw pixel clicks on app/layout mismatch)
- Postconditions & failure recovery strategy (`abort_and_replan`)
- Full lifecycle controls: list, disable, enable, delete, inspect source & version
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
import time
from typing import Any

from ..actions.parser import parse_action_line
from ..types import ActionCommand, ActionResult

_NON_REPLAYABLE_VERBS = frozenset({
    "wait",
    "noop",
    "done",
    "say",
    "pen",
    "marker",
    "circle",
    "ellipse",
    "arrow",
    "label",
    "caption",
    "clear",
    "clear_ink",
})

_RAW_COORD_ACTION_RE = re.compile(
    r"^(?:click|double_click|right_click|move|drag)\s+-?\d+",
    re.IGNORECASE,
)


def normalize_goal_key(goal: str) -> str:
    return " ".join((goal or "").strip().lower().split())


def contains_raw_coordinate_actions(actions: list[str]) -> bool:
    """Return True if any action line relies on raw screen coordinates."""
    return any(bool(_RAW_COORD_ACTION_RE.match((a or "").strip())) for a in actions)


def _infer_expected_app(actions: list[str]) -> str:
    for raw in actions:
        cmd = parse_action_line(raw)
        if cmd is not None and cmd.verb == "open_app":
            return str(cmd.args.get("text", "")).strip()
    return ""


@dataclass
class MacroEntry:
    goal_key: str
    raw_goal: str
    actions: list[str]
    success_count: int = 1
    fail_count: int = 0
    updated_at: float = 0.0
    # LL-0.9 Phase 4 Skill Engine fields (backward compatible defaults)
    app_identity: str = ""
    preconditions: dict[str, Any] = field(default_factory=dict)
    postconditions: dict[str, Any] = field(default_factory=dict)
    recovery_strategy: str = "abort_and_replan"
    enabled: bool = True
    skill_version: int = 1
    source: str = "verified_execution"
    avg_elapsed_ms: float = 0.0
    last_error: str = ""


SkillEntry = MacroEntry


class MacroStore:
    """Persists verified deterministic skills with preconditions, postconditions & recovery."""

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        min_success_count: int = 2,
        max_entries: int = 200,
    ) -> None:
        self.path = Path(path) if path else (Path.home() / ".yu-control" / "macros.json")
        self.min_success_count = max(1, int(min_success_count))
        self.max_entries = max(10, int(max_entries))
        self._entries: dict[str, MacroEntry] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(raw, list):
            return
        for item in raw:
            if not isinstance(item, dict):
                continue
            key = str(item.get("goal_key") or "").strip()
            actions = item.get("actions")
            if not key or not isinstance(actions, list) or not actions:
                continue
            clean_actions = [str(a) for a in actions if str(a).strip()]
            pre = item.get("preconditions")
            post = item.get("postconditions")
            self._entries[key] = MacroEntry(
                goal_key=key,
                raw_goal=str(item.get("raw_goal") or key),
                actions=clean_actions,
                success_count=max(1, int(item.get("success_count") or 1)),
                fail_count=max(0, int(item.get("fail_count") or 0)),
                updated_at=float(item.get("updated_at") or 0.0),
                app_identity=str(item.get("app_identity") or ""),
                preconditions=dict(pre) if isinstance(pre, dict) else {},
                postconditions=dict(post) if isinstance(post, dict) else {},
                recovery_strategy=str(item.get("recovery_strategy") or "abort_and_replan"),
                enabled=bool(item.get("enabled", True)),
                skill_version=max(1, int(item.get("skill_version") or 1)),
                source=str(item.get("source") or "verified_execution"),
                avg_elapsed_ms=float(item.get("avg_elapsed_ms") or 0.0),
                last_error=str(item.get("last_error") or ""),
            )

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            items = sorted(self._entries.values(), key=lambda e: e.updated_at, reverse=True)[: self.max_entries]
            self.path.write_text(
                json.dumps([asdict(it) for it in items], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def record_success(
        self,
        goal: str,
        results: list[ActionResult],
        *,
        verified: bool = True,
        app_identity: str = "",
        frame_size: tuple[int, int] | None = None,
        source: str = "verified_execution",
    ) -> MacroEntry | None:
        """Compile or reinforce a skill ONLY from verified successful executions."""
        if not verified:
            return None
        key = normalize_goal_key(goal)
        if not key or not results:
            return None
        if any(not r.ok for r in results):
            return None

        action_lines: list[str] = []
        total_ms = 0.0
        for r in results:
            verb = r.command.verb.strip().lower()
            if verb in _NON_REPLAYABLE_VERBS:
                continue
            raw = r.command.raw.strip()
            if raw:
                action_lines.append(raw)
                total_ms += float(getattr(r, "elapsed_ms", 0.0) or 0.0)

        if not action_lines or len(action_lines) > 12:
            return None

        uses_raw_coords = contains_raw_coordinate_actions(action_lines)
        preconditions: dict[str, Any] = {}
        clean_app = (app_identity or "").strip()
        if clean_app:
            preconditions["required_app"] = clean_app
        if uses_raw_coords:
            preconditions["uses_raw_coordinates"] = True
            if frame_size is not None and frame_size[0] > 0 and frame_size[1] > 0:
                preconditions["required_frame_size"] = [int(frame_size[0]), int(frame_size[1])]

        postconditions: dict[str, Any] = {}
        exp_app = _infer_expected_app(action_lines)
        if exp_app:
            postconditions["expected_app"] = exp_app

        now = time.time()
        existing = self._entries.get(key)
        if existing is not None and existing.actions == action_lines:
            prev_n = existing.success_count
            existing.success_count += 1
            existing.updated_at = now
            if clean_app and not existing.app_identity:
                existing.app_identity = clean_app
            if preconditions and not existing.preconditions:
                existing.preconditions = preconditions
            if postconditions and not existing.postconditions:
                existing.postconditions = postconditions
            existing.avg_elapsed_ms = round(
                (existing.avg_elapsed_ms * prev_n + total_ms) / existing.success_count,
                1,
            )
            entry = existing
        else:
            next_ver = (existing.skill_version + 1) if existing is not None else 1
            entry = MacroEntry(
                goal_key=key,
                raw_goal=goal.strip(),
                actions=action_lines,
                success_count=1,
                fail_count=0,
                updated_at=now,
                app_identity=clean_app,
                preconditions=preconditions,
                postconditions=postconditions,
                recovery_strategy="abort_and_replan",
                enabled=True,
                skill_version=next_ver,
                source=source,
                avg_elapsed_ms=round(total_ms, 1),
            )
            self._entries[key] = entry
        self._save()
        return entry

    def check_preconditions(
        self,
        entry: MacroEntry,
        *,
        foreground_title: str | None = None,
        frame_size: tuple[int, int] | None = None,
    ) -> tuple[bool, str]:
        """Verify app identity and layout preconditions before replaying a skill.

        Prevents blind coordinate replay when window/app or resolution changed.
        """
        if not entry.enabled:
            return False, "skill_disabled"

        uses_raw = bool(entry.preconditions.get("uses_raw_coordinates")) or contains_raw_coordinate_actions(entry.actions)
        req_app = str(entry.preconditions.get("required_app") or entry.app_identity or "").strip()

        if req_app and foreground_title is not None:
            fg_clean = foreground_title.strip().lower()
            req_low = req_app.lower()
            # Match either substring direction so titled documents ("a.txt - Notepad" vs "Notepad") align
            if fg_clean and (req_low not in fg_clean and fg_clean not in req_low):
                return False, f"app_mismatch(expected={req_app!r}, actual={foreground_title!r})"

        if uses_raw:
            req_size = entry.preconditions.get("required_frame_size")
            if isinstance(req_size, list) and len(req_size) == 2 and frame_size is not None:
                if (int(req_size[0]), int(req_size[1])) != (int(frame_size[0]), int(frame_size[1])):
                    return False, f"layout_mismatch(expected={req_size}, actual={list(frame_size)})"
            elif req_app and foreground_title is None:
                # Raw coordinate skill bound to an app cannot replay blindly with unknown foreground
                return False, "unknown_foreground_for_raw_coords"

        return True, "ok"

    def match(
        self,
        goal: str,
        *,
        foreground_title: str | None = None,
        frame_size: tuple[int, int] | None = None,
    ) -> MacroEntry | None:
        key = normalize_goal_key(goal)
        if not key:
            return None
        entry = self._entries.get(key)
        if entry is None or not entry.enabled:
            return None
        if entry.success_count < self.min_success_count:
            return None
        if entry.fail_count > entry.success_count:
            return None
        if foreground_title is not None or frame_size is not None:
            ok, _reason = self.check_preconditions(
                entry,
                foreground_title=foreground_title,
                frame_size=frame_size,
            )
            if not ok:
                return None
        return entry

    def parse_commands(self, entry: MacroEntry) -> list[ActionCommand]:
        cmds: list[ActionCommand] = []
        for line in entry.actions:
            cmd = parse_action_line(line)
            if cmd is None:
                return []
            cmds.append(cmd)
        return cmds

    def record_failure(self, goal_key: str, *, reason: str = "") -> None:
        entry = self._entries.get(goal_key)
        if entry is None:
            return
        entry.fail_count += 1
        if reason:
            entry.last_error = reason[:200]
        if entry.fail_count > entry.success_count:
            entry.enabled = False
        entry.updated_at = time.time()
        self._save()

    def disable_skill(self, goal_key: str) -> bool:
        entry = self._entries.get(normalize_goal_key(goal_key))
        if entry is None:
            return False
        entry.enabled = False
        entry.updated_at = time.time()
        self._save()
        return True

    def enable_skill(self, goal_key: str) -> bool:
        entry = self._entries.get(normalize_goal_key(goal_key))
        if entry is None:
            return False
        entry.enabled = True
        entry.updated_at = time.time()
        self._save()
        return True

    def delete_skill(self, goal_key: str) -> bool:
        key = normalize_goal_key(goal_key)
        if key not in self._entries:
            return False
        del self._entries[key]
        self._save()
        return True

    def list_skills(self) -> list[dict[str, Any]]:
        items = sorted(self._entries.values(), key=lambda e: e.updated_at, reverse=True)
        return [asdict(it) for it in items]

    def stats(self) -> dict[str, Any]:
        return {
            "count": len(self._entries),
            "enabled_count": sum(1 for e in self._entries.values() if e.enabled),
            "ready_count": sum(
                1 for e in self._entries.values() if e.enabled and e.success_count >= self.min_success_count
            ),
            "path": str(self.path),
        }


SkillEngine = MacroStore
