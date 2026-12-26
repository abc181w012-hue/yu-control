"""Local replayable macro store for recurring deterministic desktop tasks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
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


def normalize_goal_key(goal: str) -> str:
    return " ".join((goal or "").strip().lower().split())


@dataclass
class MacroEntry:
    goal_key: str
    raw_goal: str
    actions: list[str]
    success_count: int = 1
    fail_count: int = 0
    updated_at: float = 0.0


class MacroStore:
    """Persists deterministic action sequences and replays high-frequency skills without VLM."""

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
            self._entries[key] = MacroEntry(
                goal_key=key,
                raw_goal=str(item.get("raw_goal") or key),
                actions=[str(a) for a in actions if str(a).strip()],
                success_count=max(1, int(item.get("success_count") or 1)),
                fail_count=max(0, int(item.get("fail_count") or 0)),
                updated_at=float(item.get("updated_at") or 0.0),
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

    def record_success(self, goal: str, results: list[ActionResult]) -> MacroEntry | None:
        key = normalize_goal_key(goal)
        if not key or not results:
            return None
        if any(not r.ok for r in results):
            return None

        action_lines: list[str] = []
        for r in results:
            verb = r.command.verb.strip().lower()
            if verb in _NON_REPLAYABLE_VERBS:
                continue
            raw = r.command.raw.strip()
            if raw:
                action_lines.append(raw)

        if not action_lines or len(action_lines) > 12:
            return None

        now = time.time()
        existing = self._entries.get(key)
        if existing is not None and existing.actions == action_lines:
            existing.success_count += 1
            existing.updated_at = now
            entry = existing
        else:
            entry = MacroEntry(
                goal_key=key,
                raw_goal=goal.strip(),
                actions=action_lines,
                success_count=1,
                fail_count=0,
                updated_at=now,
            )
            self._entries[key] = entry
        self._save()
        return entry

    def match(self, goal: str) -> MacroEntry | None:
        key = normalize_goal_key(goal)
        if not key:
            return None
        entry = self._entries.get(key)
        if entry is None:
            return None
        if entry.success_count < self.min_success_count:
            return None
        if entry.fail_count > entry.success_count:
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

    def record_failure(self, goal_key: str) -> None:
        entry = self._entries.get(goal_key)
        if entry is None:
            return
        entry.fail_count += 1
        entry.updated_at = time.time()
        self._save()

    def stats(self) -> dict[str, Any]:
        return {
            "count": len(self._entries),
            "ready_count": sum(1 for e in self._entries.values() if e.success_count >= self.min_success_count),
            "path": str(self.path),
        }
