from __future__ import annotations

import io
import time

from PIL import Image, ImageDraw

from skydive_agent.agent.latent_verifier import LatentStateVerifier


def _make_jpeg(bg: tuple[int, int, int], rect: tuple[int, int, int, int, tuple[int, int, int]] | None = None) -> bytes:
    img = Image.new("RGB", (256, 256), bg)
    if rect is not None:
        x0, y0, x1, y1, color = rect
        draw = ImageDraw.Draw(img)
        draw.rectangle([x0, y0, x1, y1], fill=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def test_latent_verifier_distinguishes_identical_vs_changed_frames() -> None:
    verifier = LatentStateVerifier(model_path="nonexistent_dinov2.onnx", change_threshold=0.05)
    img_a = _make_jpeg((24, 28, 36))
    img_b = _make_jpeg((24, 28, 36), (40, 40, 210, 210, (235, 240, 250)))

    same = verifier.compare_frames(img_a, img_a)
    assert same.effective_distance == 0.0
    assert same.meaningful_change is False

    changed = verifier.compare_frames(img_a, img_b)
    assert changed.effective_distance > 0.05
    assert changed.meaningful_change is True
    assert changed.backend == "structural_fallback"


def test_latent_verifier_local_patch_focus_detects_targeted_change() -> None:
    verifier = LatentStateVerifier(model_path="nonexistent_dinov2.onnx", change_threshold=0.04)
    img_a = _make_jpeg((30, 30, 30))
    # Change only a small button area around (0.8, 0.8)
    img_b = _make_jpeg((30, 30, 30), (190, 190, 224, 224, (240, 80, 60)))

    delta_far = verifier.compare_frames(img_a, img_b, focus_norm_xy=(0.1, 0.1))
    delta_hit = verifier.compare_frames(img_a, img_b, focus_norm_xy=(0.8, 0.8))
    assert delta_far.local_distance is not None
    assert delta_hit.local_distance is not None
    assert delta_hit.local_distance > delta_far.local_distance


def test_latent_verifier_idle_unload_releases_session() -> None:
    verifier = LatentStateVerifier(model_path="nonexistent_dinov2.onnx", idle_unload_s=10.0)
    verifier._session = object()
    verifier._last_used_at = time.monotonic() - 15.0
    assert verifier.is_loaded is True
    assert verifier.maybe_unload_if_idle() is True
    assert verifier.is_loaded is False
