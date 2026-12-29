"""Offline real desktop DINOv2 trajectory miner for Mini-JEPA / yu-jepa-train.

Scans archived sessions under `runs/desktop` and `runs/bench_v2/sessions/*`, pairs each
real GUI `fast_action` with its pre-action and post-action on-disk screenshots, encodes each
unique screenshot once with local `dinov2_small.onnx` (`LatentStateVerifier`), and appends
idempotently into `TrajectoryStore` (`~/.yu-control/trajectories`).

Usage:
  .venv\\Scripts\\python.exe scripts\\mine_desktop_trajectories.py --dry-run
  .venv\\Scripts\\python.exe scripts\\mine_desktop_trajectories.py --clean-non-gui
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from skydive_agent.agent.latent_verifier import LatentEmbedding, LatentStateVerifier, _cosine_distance
from skydive_agent.context.trajectory_store import TrajectoryStore

NON_GUI_VERBS = frozenset({
    "",
    "done",
    "noop",
    "say",
    "look",
    "wait",
    "escalate",
    "clear",
    "pen",
    "marker",
    "label",
    "caption",
})


@dataclass(frozen=True)
class MinedPair:
    source_key: str
    session_label: str
    goal: str
    step: int
    action_raw: str
    verb: str
    pre_path: Path
    post_path: Path
    focus_norm_xy: tuple[float, float] | None


def _extract_focus_norm(action_result: dict[str, Any], width: int, height: int) -> tuple[float, float] | None:
    args = action_result.get("args")
    if not isinstance(args, dict):
        return None
    if "x" not in args or "y" not in args:
        return None
    try:
        x = float(args["x"])
        y = float(args["y"])
        nx = x / max(1.0, float(width)) if x > 1.0 else x
        ny = y / max(1.0, float(height)) if y > 1.0 else y
        return (max(0.0, min(1.0, nx)), max(0.0, min(1.0, ny)))
    except (TypeError, ValueError):
        return None


def extract_session_pairs(
    session_dir: Path,
    *,
    session_label: str | None = None,
    max_dt_s: float = 20.0,
) -> list[MinedPair]:
    """Extract chronological real GUI `(pre_frame, action, post_frame)` pairs from one session dir."""
    ev_path = session_dir / "events.jsonl"
    if not ev_path.is_file():
        return []

    label = session_label or session_dir.name
    events: list[dict[str, Any]] = []
    for ln in ev_path.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict):
                events.append(obj)
        except Exception:
            continue

    pairs: list[MinedPair] = []
    current_goal = ""
    last_shot: dict[str, Any] | None = None
    last_shot_path: Path | None = None

    for idx, ev in enumerate(events):
        kind = ev.get("kind")
        if kind == "user_input":
            txt = str(ev.get("text") or "").strip()
            if txt:
                current_goal = txt
        elif kind == "screenshot":
            rel_file = str(ev.get("file") or "").strip()
            if rel_file:
                cand = session_dir / rel_file
                if cand.is_file():
                    last_shot = ev
                    last_shot_path = cand
        elif kind == "fast_action":
            if last_shot is None or last_shot_path is None:
                continue
            results = ev.get("results") or []
            if not isinstance(results, list):
                continue
            gui_acts = [
                r
                for r in results
                if isinstance(r, dict)
                and r.get("ok", True)
                and str(r.get("verb") or "").strip().lower() not in NON_GUI_VERBS
            ]
            if not gui_acts:
                continue
            chosen = gui_acts[-1]
            action_raw = str(chosen.get("raw") or "").strip()
            verb = str(chosen.get("verb") or "").strip().lower()
            if not action_raw or verb in NON_GUI_VERBS:
                continue

            t_act = float(ev.get("ts") or 0.0)
            post_shot: dict[str, Any] | None = None
            post_path: Path | None = None
            for nxt in events[idx + 1 : idx + 8]:
                nk = nxt.get("kind")
                if nk == "user_input":
                    break
                if nk == "fast_action":
                    nxt_res = nxt.get("results") or []
                    if any(
                        isinstance(r, dict) and str(r.get("verb") or "").strip().lower() not in NON_GUI_VERBS
                        for r in nxt_res
                    ):
                        break
                if nk == "screenshot":
                    rel_post = str(nxt.get("file") or "").strip()
                    dt = float(nxt.get("ts") or 0.0) - t_act
                    if rel_post and -1.0 <= dt <= max_dt_s:
                        cand_post = session_dir / rel_post
                        if cand_post.is_file() and cand_post != last_shot_path:
                            post_shot = nxt
                            post_path = cand_post
                            break

            if post_shot is None or post_path is None:
                continue

            w = int(post_shot.get("width") or last_shot.get("width") or 1280)
            h = int(post_shot.get("height") or last_shot.get("height") or 720)
            focus_xy = _extract_focus_norm(chosen, w, h)
            ev_id = str(ev.get("event_id") or f"idx_{idx}")
            source_key = f"{label}:{ev_id}:{last_shot_path.name}->{post_path.name}"
            pairs.append(
                MinedPair(
                    source_key=source_key,
                    session_label=label,
                    goal=current_goal or f"[mined:{label}]",
                    step=int(ev.get("step") or 1),
                    action_raw=action_raw,
                    verb=verb,
                    pre_path=last_shot_path,
                    post_path=post_path,
                    focus_norm_xy=focus_xy,
                )
            )
    return pairs


def discover_session_dirs(runs_root: Path, sources: list[str]) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    for src in sources:
        s = src.strip()
        if not s:
            continue
        if s == "desktop":
            p = runs_root / "desktop"
            if (p / "events.jsonl").is_file():
                out.append(("desktop", p))
        elif s == "bench_v2":
            bdir = runs_root / "bench_v2" / "sessions"
            if bdir.is_dir():
                for child in sorted(bdir.iterdir()):
                    if child.is_dir() and (child / "events.jsonl").is_file():
                        out.append((f"bench_v2/{child.name}", child))
        else:
            p = Path(s) if Path(s).is_absolute() else (runs_root / s)
            if (p / "events.jsonl").is_file():
                out.append((p.name, p))
            elif p.is_dir():
                for child in sorted(p.iterdir()):
                    if child.is_dir() and (child / "events.jsonl").is_file():
                        out.append((f"{p.name}/{child.name}", child))
    return out


def clean_non_gui_records(store: TrajectoryStore) -> int:
    """Remove legacy non-GUI (`done`/`noop`/`say`/`look`/`escalate`/overlay) entries from TrajectoryStore."""
    if not store.events_path.is_file():
        return 0
    kept_lines: list[str] = []
    removed = 0
    for ln in store.events_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        if not s:
            continue
        try:
            meta = json.loads(s)
        except Exception:
            continue
        act = str(meta.get("action") or "").strip()
        verb = act.split()[0].lower() if act else ""
        if verb in NON_GUI_VERBS:
            removed += 1
            vf = str(meta.get("vec_file") or "").strip()
            if vf:
                (store.vectors_dir / vf).unlink(missing_ok=True)
            continue
        kept_lines.append(s)
    if removed > 0:
        store.events_path.write_text("\n".join(kept_lines) + ("\n" if kept_lines else ""), encoding="utf-8")
    return removed


def _compute_effective_distance(
    emb_pre: LatentEmbedding,
    emb_post: LatentEmbedding,
    focus_norm_xy: tuple[float, float] | None,
) -> float:
    g_dist = _cosine_distance(emb_pre.global_vec, emb_post.global_vec)
    if (
        focus_norm_xy is not None
        and emb_pre.patch_grid is not None
        and emb_post.patch_grid is not None
        and emb_pre.patch_grid.shape == emb_post.patch_grid.shape
    ):
        gh, gw = emb_pre.patch_grid.shape[:2]
        cx = int(max(0.0, min(0.999, focus_norm_xy[0])) * gw)
        cy = int(max(0.0, min(0.999, focus_norm_xy[1])) * gh)
        p1 = emb_pre.patch_grid[max(0, cy - 1) : min(gh, cy + 2), max(0, cx - 1) : min(gw, cx + 2)]
        p2 = emb_post.patch_grid[max(0, cy - 1) : min(gh, cy + 2), max(0, cx - 1) : min(gw, cx + 2)]
        l_dist = float(max(0.0, min(2.0, 1.0 - float(np.mean(np.sum(p1 * p2, axis=-1))))))
        return round(max(g_dist, l_dist), 4)
    return round(g_dist, 4)


def mine_trajectories(
    *,
    runs_root: Path,
    sources: list[str],
    out_dir: Path,
    max_samples: int = 5000,
    max_dt_s: float = 20.0,
    provider: str = "cpu",
    clean_non_gui: bool = False,
    dry_run: bool = False,
    require_dinov2: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    session_dirs = discover_session_dirs(runs_root, sources)
    all_pairs: list[MinedPair] = []
    per_source = Counter()
    for label, sdir in session_dirs:
        extracted = extract_session_pairs(sdir, session_label=label, max_dt_s=max_dt_s)
        all_pairs.extend(extracted)
        root_key = label.split("/", 1)[0]
        per_source[root_key] += len(extracted)

    store = TrajectoryStore(out_dir, max_samples=max_samples)
    cleaned_legacy = clean_non_gui_records(store) if (clean_non_gui and not dry_run) else 0
    existing_keys = store.existing_source_keys()

    pending = [p for p in all_pairs if p.source_key not in existing_keys]
    verbs_discovered = Counter(p.verb for p in all_pairs)

    if dry_run:
        return {
            "dry_run": True,
            "sessions_scanned": len(session_dirs),
            "discovered_pairs": len(all_pairs),
            "already_in_store": len(all_pairs) - len(pending),
            "pending_to_mine": len(pending),
            "per_source": dict(per_source),
            "verbs": dict(verbs_discovered),
        }

    verifier = LatentStateVerifier(provider=provider, idle_unload_s=3600.0)
    if require_dinov2 and not verifier.has_onnx_model:
        raise RuntimeError(f"DINOv2 ONNX model not found at {verifier.model_path}")

    emb_cache: dict[Path, LatentEmbedding] = {}
    unique_encoded = 0
    newly_mined = 0
    failed_encode = 0
    mined_verbs = Counter()

    def _encode_cached(jpg_path: Path) -> LatentEmbedding | None:
        nonlocal unique_encoded
        if jpg_path in emb_cache:
            return emb_cache[jpg_path]
        try:
            emb = verifier.encode(jpg_path.read_bytes())
        except Exception:
            return None
        if require_dinov2 and not emb.backend.startswith("dinov2_onnx"):
            return None
        emb_cache[jpg_path] = emb
        unique_encoded += 1
        return emb

    try:
        for i, pair in enumerate(pending, 1):
            emb_pre = _encode_cached(pair.pre_path)
            emb_post = _encode_cached(pair.post_path)
            if emb_pre is None or emb_post is None:
                failed_encode += 1
                continue
            eff_dist = _compute_effective_distance(emb_pre, emb_post, pair.focus_norm_xy)
            sid = store.record_transition(
                goal=pair.goal,
                step=pair.step,
                action_raw=pair.action_raw,
                ok=True,
                pre_vec=emb_pre.global_vec,
                post_vec=emb_post.global_vec,
                effective_distance=eff_dist,
                backend=emb_post.backend,
                source_key=pair.source_key,
            )
            if sid is not None:
                newly_mined += 1
                mined_verbs[pair.verb] += 1
            if i % 50 == 0 or i == len(pending):
                print(
                    f"[mine] {i}/{len(pending)} pairs processed | newly_mined={newly_mined} "
                    f"| unique_frames_encoded={unique_encoded} ({time.perf_counter() - t0:.1f}s)",
                    file=sys.stderr,
                    flush=True,
                )
    finally:
        verifier.unload()

    total_after = len(store.load_dataset())
    return {
        "dry_run": False,
        "sessions_scanned": len(session_dirs),
        "discovered_pairs": len(all_pairs),
        "cleaned_legacy_non_gui": cleaned_legacy,
        "skipped_existing": len(all_pairs) - len(pending),
        "newly_mined": newly_mined,
        "failed_encode": failed_encode,
        "unique_frames_encoded": unique_encoded,
        "per_source": dict(per_source),
        "mined_verbs": dict(mined_verbs),
        "total_store_samples": total_after,
        "out_dir": str(out_dir),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Mine real desktop DINOv2 trajectories from runs/desktop & bench_v2")
    parser.add_argument("--runs-root", default=str(REPO_ROOT / "runs"))
    parser.add_argument("--sources", default="desktop,bench_v2", help="Comma-separated sources under runs/")
    parser.add_argument("--out", default=str(Path.home() / ".yu-control" / "trajectories"))
    parser.add_argument("--max-samples", type=int, default=5000)
    parser.add_argument("--max-dt", type=float, default=20.0)
    parser.add_argument("--provider", default="cpu", choices=("cpu", "cuda", "dml"))
    parser.add_argument("--clean-non-gui", action="store_true", help="Remove legacy done/noop/say/look entries first")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    report = mine_trajectories(
        runs_root=Path(args.runs_root),
        sources=sources,
        out_dir=Path(args.out),
        max_samples=args.max_samples,
        max_dt_s=args.max_dt,
        provider=args.provider,
        clean_non_gui=args.clean_non_gui,
        dry_run=args.dry_run,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
