"""Local (z_t, a_t, z_{t+1}) latent trajectory collector for Phase 3 JEPA Predictor training."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import numpy as np


class TrajectoryStore:
    """Stores compact frozen DINOv2 latent transitions to local JSONL + compressed NPZ files."""

    def __init__(
        self,
        base_dir: str | Path | None = None,
        *,
        max_samples: int = 20000,
    ) -> None:
        self.base_dir = Path(base_dir) if base_dir else (Path.home() / ".yu-control" / "trajectories")
        self.vectors_dir = self.base_dir / "vectors"
        self.events_path = self.base_dir / "events.jsonl"
        self.max_samples = max(20, int(max_samples))
        self._seq_counter = 0

    def existing_source_keys(self) -> set[str]:
        if not self.events_path.is_file():
            return set()
        keys: set[str] = set()
        try:
            for line in self.events_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    meta = json.loads(line)
                except Exception:
                    continue
                sk = meta.get("source_key")
                if isinstance(sk, str) and sk:
                    keys.add(sk)
        except Exception:
            pass
        return keys

    def record_transition(
        self,
        *,
        goal: str,
        step: int,
        action_raw: str,
        ok: bool,
        pre_vec: np.ndarray,
        post_vec: np.ndarray,
        effective_distance: float,
        backend: str,
        source_key: str | None = None,
        pre_patch_vec: np.ndarray | None = None,
        post_patch_vec: np.ndarray | None = None,
    ) -> str | None:
        try:
            self.vectors_dir.mkdir(parents=True, exist_ok=True)
            ts_ms = int(time.time() * 1000)
            self._seq_counter += 1
            sample_id = f"tr_{ts_ms}_{step}_{self._seq_counter}"
            vec_path = self.vectors_dir / f"{sample_id}.npz"
            while vec_path.exists():
                self._seq_counter += 1
                sample_id = f"tr_{ts_ms}_{step}_{self._seq_counter}"
                vec_path = self.vectors_dir / f"{sample_id}.npz"
            payload: dict[str, Any] = {
                "z_pre": np.asarray(pre_vec, dtype=np.float16),
                "z_post": np.asarray(post_vec, dtype=np.float16),
            }
            if pre_patch_vec is not None and post_patch_vec is not None:
                payload["z_patch_pre"] = np.asarray(pre_patch_vec, dtype=np.float16)
                payload["z_patch_post"] = np.asarray(post_patch_vec, dtype=np.float16)
            np.savez_compressed(vec_path, **payload)
            record: dict[str, Any] = {
                "id": sample_id,
                "ts": round(time.time(), 3),
                "goal": goal[:160],
                "step": int(step),
                "action": action_raw[:200],
                "ok": bool(ok),
                "effective_distance": round(float(effective_distance), 4),
                "backend": backend,
                "vec_file": vec_path.name,
            }
            if source_key:
                record["source_key"] = source_key
            with self.events_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._prune_old_vectors()
            return sample_id
        except Exception:
            return None

    def _prune_old_vectors(self) -> None:
        try:
            files = sorted(self.vectors_dir.glob("tr_*.npz"), key=lambda p: p.stat().st_mtime)
            excess = len(files) - self.max_samples
            for old in files[: max(0, excess)]:
                old.unlink(missing_ok=True)
        except Exception:
            pass

    def load_dataset(self, limit: int | None = None) -> list[dict[str, Any]]:
        if not self.events_path.is_file():
            return []
        rows: list[dict[str, Any]] = []
        try:
            lines = self.events_path.read_text(encoding="utf-8").splitlines()
        except Exception:
            return []
        if limit is not None and limit > 0:
            lines = lines[-limit:]
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                meta = json.loads(line)
                vec_file = self.vectors_dir / str(meta.get("vec_file") or "")
                if not vec_file.is_file():
                    continue
                with np.load(vec_file) as data:
                    meta["z_pre"] = np.asarray(data["z_pre"], dtype=np.float32)
                    meta["z_post"] = np.asarray(data["z_post"], dtype=np.float32)
                    if "z_patch_pre" in data and "z_patch_post" in data:
                        meta["z_patch_pre"] = np.asarray(data["z_patch_pre"], dtype=np.float32)
                        meta["z_patch_post"] = np.asarray(data["z_patch_post"], dtype=np.float32)
                rows.append(meta)
            except Exception:
                continue
        return rows
