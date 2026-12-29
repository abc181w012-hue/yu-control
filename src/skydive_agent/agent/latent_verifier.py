"""Lightweight DINOv2-small ONNX latent state verifier (JEPA-inspired semantic change gate)."""

from __future__ import annotations

from dataclasses import dataclass
import io
import os
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np
from PIL import Image

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
_DEFAULT_MODEL_PATH = Path.home() / ".yu-control" / "models" / "dinov2_small.onnx"


@dataclass(frozen=True)
class LatentEmbedding:
    global_vec: np.ndarray
    patch_grid: np.ndarray | None
    backend: str


@dataclass(frozen=True)
class LatentDelta:
    global_distance: float
    local_distance: float | None
    effective_distance: float
    meaningful_change: bool
    backend: str
    elapsed_ms: float


def _l2_normalize(vec: np.ndarray, axis: int = -1) -> np.ndarray:
    norm = np.linalg.norm(vec, axis=axis, keepdims=True)
    return vec / np.maximum(norm, 1e-8)


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    sim = float(np.sum(a * b))
    return float(max(0.0, min(2.0, 1.0 - sim)))


def _decode_rgb_image(jpeg_bytes: bytes, size: tuple[int, int]) -> np.ndarray:
    with Image.open(io.BytesIO(jpeg_bytes)) as img:
        rgb = img.convert("RGB").resize(size, Image.Resampling.BILINEAR)
        return np.asarray(rgb, dtype=np.float32) / 255.0


class LatentStateVerifier:
    """Computes semantic visual change between pre/post action frames via DINOv2-small ONNX."""

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        provider: str = "cpu",
        idle_unload_s: float = 60.0,
        change_threshold: float = 0.06,
    ) -> None:
        env_path = os.environ.get("YU_DINOV2_ONNX", "").strip()
        resolved = Path(model_path) if model_path else (Path(env_path) if env_path else _DEFAULT_MODEL_PATH)
        self.model_path = resolved
        self.provider = (provider or "cpu").strip().lower()
        self.idle_unload_s = max(5.0, float(idle_unload_s))
        self.change_threshold = max(0.005, float(change_threshold))

        self._lock = threading.Lock()
        self._session: Any = None
        self._input_name: str = ""
        self._last_used_at: float = 0.0
        self._backend_name: str = "structural_fallback"

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._session is not None

    @property
    def has_onnx_model(self) -> bool:
        return self.model_path.is_file()

    def unload(self) -> None:
        with self._lock:
            self._session = None
            self._input_name = ""

    def maybe_unload_if_idle(self, now: float | None = None) -> bool:
        ts = time.monotonic() if now is None else now
        with self._lock:
            if self._session is not None and self._last_used_at > 0.0:
                if (ts - self._last_used_at) >= self.idle_unload_s:
                    self._session = None
                    self._input_name = ""
                    return True
        return False

    def _ensure_session(self) -> tuple[Any, str] | None:
        if not self.model_path.is_file():
            return None
        with self._lock:
            if self._session is not None:
                self._last_used_at = time.monotonic()
                return self._session, self._input_name
            try:
                import onnxruntime as ort

                providers = self._resolve_providers(ort.get_available_providers())
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 2))
                sess = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=providers)
                self._session = sess
                self._input_name = sess.get_inputs()[0].name
                self._backend_name = f"dinov2_onnx:{providers[0]}"
                self._last_used_at = time.monotonic()
                return self._session, self._input_name
            except Exception:
                self._session = None
                self._input_name = ""
                return None

    def _resolve_providers(self, available: list[str]) -> list[str]:
        if self.provider == "cuda" and "CUDAExecutionProvider" in available:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if self.provider in ("dml", "directml") and "DmlExecutionProvider" in available:
            return ["DmlExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]

    def _encode_structural_fallback(self, jpeg_bytes: bytes) -> LatentEmbedding:
        # 16x16 low-frequency RGB + Sobel-like gradient grid, resilient to cursor blink and tiny noise
        arr = _decode_rgb_image(jpeg_bytes, (32, 32))
        gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
        gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
        feat_32 = np.stack([arr[:, :, 0], arr[:, :, 1], arr[:, :, 2], gx, gy], axis=-1)
        # Pool 32x32 -> 16x16 patches (each patch 5-dim)
        patch_grid = feat_32.reshape(16, 2, 16, 2, 5).mean(axis=(1, 3)).astype(np.float32)
        patch_norm = _l2_normalize(patch_grid, axis=-1)
        global_vec = _l2_normalize(patch_grid.reshape(-1), axis=-1)
        return LatentEmbedding(global_vec=global_vec, patch_grid=patch_norm, backend="structural_fallback")

    def encode(self, jpeg_bytes: bytes) -> LatentEmbedding:
        self.maybe_unload_if_idle()
        sess_pair = self._ensure_session()
        if sess_pair is None:
            return self._encode_structural_fallback(jpeg_bytes)

        sess, input_name = sess_pair
        arr = _decode_rgb_image(jpeg_bytes, (224, 224))
        nchw = np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)
        nchw = (nchw - _IMAGENET_MEAN) / _IMAGENET_STD

        outputs = sess.run(None, {input_name: nchw})
        out0 = np.asarray(outputs[0], dtype=np.float32)
        if out0.ndim == 3 and out0.shape[1] >= 2:
            cls_vec = _l2_normalize(out0[0, 0], axis=-1)
            patches = out0[0, 1:]
            side = int(round(np.sqrt(patches.shape[0])))
            patch_grid = (
                _l2_normalize(patches[: side * side].reshape(side, side, -1), axis=-1)
                if side * side == patches.shape[0]
                else None
            )
        else:
            cls_vec = _l2_normalize(out0.reshape(-1), axis=-1)
            patch_grid = None
        return LatentEmbedding(global_vec=cls_vec, patch_grid=patch_grid, backend=self._backend_name)

    def compare_frames_with_embeddings(
        self,
        pre_jpg: bytes | None,
        post_jpg: bytes | None,
        *,
        focus_norm_xy: tuple[float, float] | None = None,
    ) -> tuple[LatentDelta, np.ndarray | None, np.ndarray | None]:
        t0 = time.perf_counter()
        if not pre_jpg or not post_jpg:
            return (
                LatentDelta(
                    global_distance=1.0,
                    local_distance=None,
                    effective_distance=1.0,
                    meaningful_change=True,
                    backend="missing_frame",
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                ),
                None,
                None,
            )
        if pre_jpg == post_jpg:
            return (
                LatentDelta(
                    global_distance=0.0,
                    local_distance=0.0 if focus_norm_xy else None,
                    effective_distance=0.0,
                    meaningful_change=False,
                    backend="identical_bytes",
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                ),
                None,
                None,
            )

        try:
            emb_pre = self.encode(pre_jpg)
            emb_post = self.encode(post_jpg)
        except Exception:
            return (
                LatentDelta(
                    global_distance=1.0,
                    local_distance=None,
                    effective_distance=1.0,
                    meaningful_change=True,
                    backend="decode_fallback",
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                ),
                None,
                None,
            )
        g_dist = _cosine_distance(emb_pre.global_vec, emb_post.global_vec)
        l_dist: float | None = None
        self.last_focus_patch_pair: tuple[np.ndarray, np.ndarray] | None = None

        if (
            focus_norm_xy is not None
            and emb_pre.patch_grid is not None
            and emb_post.patch_grid is not None
            and emb_pre.patch_grid.shape == emb_post.patch_grid.shape
        ):
            gh, gw = emb_pre.patch_grid.shape[:2]
            nx = max(0.0, min(0.999, float(focus_norm_xy[0])))
            ny = max(0.0, min(0.999, float(focus_norm_xy[1])))
            cx = int(nx * gw)
            cy = int(ny * gh)
            y0, y1 = max(0, cy - 1), min(gh, cy + 2)
            x0, x1 = max(0, cx - 1), min(gw, cx + 2)
            p1 = emb_pre.patch_grid[y0:y1, x0:x1]
            p2 = emb_post.patch_grid[y0:y1, x0:x1]
            sims = np.sum(p1 * p2, axis=-1)
            l_dist = float(max(0.0, min(2.0, 1.0 - float(np.mean(sims)))))
            v1 = self.extract_focus_patch_vec(emb_pre.patch_grid, focus_norm_xy)
            v2 = self.extract_focus_patch_vec(emb_post.patch_grid, focus_norm_xy)
            if v1 is not None and v2 is not None:
                self.last_focus_patch_pair = (v1, v2)

        eff = max(g_dist, l_dist) if l_dist is not None else g_dist
        delta = LatentDelta(
            global_distance=round(g_dist, 4),
            local_distance=round(l_dist, 4) if l_dist is not None else None,
            effective_distance=round(eff, 4),
            meaningful_change=eff >= self.change_threshold,
            backend=emb_post.backend,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
        return delta, emb_pre.global_vec, emb_post.global_vec

    @staticmethod
    def extract_focus_patch_vec(
        patch_grid: np.ndarray | None,
        focus_norm_xy: tuple[float, float] | None,
    ) -> np.ndarray | None:
        """Extract an L2-normalized 384-dim mean vector over the 3x3 DINOv2 patch neighborhood around (nx, ny)."""
        if patch_grid is None or focus_norm_xy is None or patch_grid.ndim != 3:
            return None
        gh, gw = patch_grid.shape[:2]
        if gh <= 0 or gw <= 0:
            return None
        nx = max(0.0, min(0.999, float(focus_norm_xy[0])))
        ny = max(0.0, min(0.999, float(focus_norm_xy[1])))
        cx = int(nx * gw)
        cy = int(ny * gh)
        y0, y1 = max(0, cy - 1), min(gh, cy + 2)
        x0, x1 = max(0, cx - 1), min(gw, cx + 2)
        mean_vec = np.mean(patch_grid[y0:y1, x0:x1], axis=(0, 1)).astype(np.float32)
        norm = float(np.linalg.norm(mean_vec))
        return mean_vec / max(norm, 1e-8)

    def compare_frames(
        self,
        pre_jpg: bytes | None,
        post_jpg: bytes | None,
        *,
        focus_norm_xy: tuple[float, float] | None = None,
    ) -> LatentDelta:
        delta, _, _ = self.compare_frames_with_embeddings(pre_jpg, post_jpg, focus_norm_xy=focus_norm_xy)
        return delta

    def semantic_diff_score(self, pre_jpg: bytes | None, post_jpg: bytes | None) -> float:
        return self.compare_frames(pre_jpg, post_jpg).effective_distance
