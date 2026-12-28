"""Pure image and screen-frame operations extracted from SkyDiveRuntime."""
from __future__ import annotations

import io
import math

from PIL import Image, ImageDraw

from ..actions.executor import _catmull_rom_smooth
from ..types import ActionResult, ScreenFrame


def annotate_pointer_marker(
    frame: ScreenFrame | None,
    step_results: list[ActionResult],
    *,
    coord_space: str = "pixel",
) -> tuple[ScreenFrame | None, tuple[int, int] | None]:
    """Draw a red crosshair at the last pointer target and mirror desktop overlay strokes."""
    if frame is None:
        return None, None
    pt: tuple[int, int] | None = None
    for r in reversed(step_results):
        v = r.command.verb.lower()
        a = r.command.args
        if v in ("click", "double_click", "right_click", "move", "scroll") and "x" in a and "y" in a:
            pt = (int(a["x"]), int(a["y"]))
            break
        if v == "drag" and "x2" in a and "y2" in a:
            pt = (int(a["x2"]), int(a["y2"]))
            break
        if v in ("click_element", "set_text") and "id" in a:
            try:
                from ..actions.windows_uia import get_uia_snapshot_entry

                snap = get_uia_snapshot_entry(int(a["id"]))
                if snap is not None:
                    pt = (int(snap["frame_cx"]), int(snap["frame_cy"]))
                    break
            except Exception:
                pass
    ink_cmds = [r.command for r in step_results if r.ok and r.command.verb.lower() in ("circle", "ellipse", "stroke")]
    if pt is None and not ink_cmds:
        return frame, None
    try:
        with Image.open(io.BytesIO(frame.jpeg_bytes)) as raw_im:
            im = raw_im.convert("RGB")
            w, h = im.size
            draw = ImageDraw.Draw(im)

            def _map_xy(x: float, y: float) -> tuple[float, float]:
                if coord_space == "pixel":
                    return (max(0.0, min(float(w - 1), float(x))), max(0.0, min(float(h - 1), float(y))))
                return (
                    max(0.0, min(1000.0, float(x))) / 1000.0 * max(1, w - 1),
                    max(0.0, min(1000.0, float(y))) / 1000.0 * max(1, h - 1),
                )

            for cmd in ink_cmds:
                cv = cmd.verb.lower()
                ca = cmd.args
                if cv == "circle":
                    cx_f, cy_f = _map_xy(float(ca["cx"]), float(ca["cy"]))
                    rx_f, _ = _map_xy(float(ca["cx"]) + float(ca["r"]), float(ca["cy"]))
                    rad_f = max(2.0, abs(rx_f - cx_f))
                    segs = max(16, min(72, int(ca.get("segments", 36))))
                    pts = [(cx_f + rad_f * math.cos(2.0 * math.pi * i / segs), cy_f + rad_f * math.sin(2.0 * math.pi * i / segs)) for i in range(segs + 1)]
                    draw.line(pts, fill=(252, 199, 46), width=5)
                elif cv == "ellipse":
                    cx_f, cy_f = _map_xy(float(ca["cx"]), float(ca["cy"]))
                    rx_f, _ = _map_xy(float(ca["cx"]) + float(ca["rx"]), float(ca["cy"]))
                    _, ry_f = _map_xy(float(ca["cx"]), float(ca["cy"]) + float(ca["ry"]))
                    rx_v, ry_v = max(2.0, abs(rx_f - cx_f)), max(2.0, abs(ry_f - cy_f))
                    ang = math.radians(float(ca.get("angle", 0.0)))
                    cs, sn = math.cos(ang), math.sin(ang)
                    segs = max(16, min(72, int(ca.get("segments", 36))))
                    pts = []
                    for i in range(segs + 1):
                        th = 2.0 * math.pi * i / segs
                        lx, ly = rx_v * math.cos(th), ry_v * math.sin(th)
                        pts.append((cx_f + lx * cs - ly * sn, cy_f + lx * sn + ly * cs))
                    col = (46, 209, 122) if (cy_f > h * 0.56 and max(rx_v, ry_v) < min(w, h) * 0.11) else (245, 76, 138)
                    draw.line(pts, fill=col, width=5)
                elif cv == "stroke":
                    raw_pts = [_map_xy(float(p[0]), float(p[1])) for p in (ca.get("points") or []) if len(p) >= 2]
                    smooth = _catmull_rom_smooth(raw_pts)
                    if len(smooth) >= 2:
                        dx = abs(raw_pts[-1][0] - raw_pts[0][0])
                        dy = raw_pts[-1][1] - raw_pts[0][1]
                        col = (46, 209, 122) if dy > max(40.0, dx * 1.1) else (56, 189, 248)
                        draw.line(smooth, fill=col, width=5)

            if pt is not None:
                # SayHand-inspired hollow red ring with white edge & 4 outward short pointers:
                # keeps the exact center pixels completely unobstructed so VLM sees click precision clearly.
                cx_i, cy_i = int(round(_map_xy(pt[0], pt[1])[0])), int(round(_map_xy(pt[0], pt[1])[1]))
                rad = 16
                tick = 11
                draw.ellipse((cx_i - rad - 2, cy_i - rad - 2, cx_i + rad + 2, cy_i + rad + 2), outline=(255, 255, 255), width=2)
                draw.ellipse((cx_i - rad, cy_i - rad, cx_i + rad, cy_i + rad), outline=(235, 28, 28), width=3)
                for seg in (
                    (cx_i - rad - tick, cy_i, cx_i - rad - 1, cy_i),
                    (cx_i + rad + 1, cy_i, cx_i + rad + tick, cy_i),
                    (cx_i, cy_i - rad - tick, cx_i, cy_i - rad - 1),
                    (cx_i, cy_i + rad + 1, cx_i, cy_i + rad + tick),
                ):
                    draw.line(seg, fill=(255, 255, 255), width=4)
                    draw.line(seg, fill=(235, 28, 28), width=2)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=65)
            return ScreenFrame(
                jpeg_bytes=buf.getvalue(),
                width=w,
                height=h,
                seq=frame.seq,
                ts=frame.ts,
                mime_type="image/jpeg",
                bounds=frame.bounds,
            ), pt
    except Exception:
        return frame, pt


def crop_pointer_roi(
    frame: ScreenFrame | None,
    marker_pt: tuple[int, int] | None,
    *,
    roi_size: int = 512,
    coord_space: str = "pixel",
) -> tuple[ScreenFrame | None, tuple[int, int, int, int] | None]:
    """Crop a 1:1 local ROI around `marker_pt` when the frame exceeds `roi_size * 1.25`."""
    if frame is None or marker_pt is None or roi_size < 128:
        return None, None
    if max(frame.width, frame.height) <= int(roi_size * 1.25):
        return None, None
    try:
        with Image.open(io.BytesIO(frame.jpeg_bytes)) as raw_im:
            im = raw_im.convert("RGB")
            w, h = im.size
            if max(w, h) <= int(roi_size * 1.25):
                return None, None
            if coord_space == "pixel":
                cx = int(round(max(0.0, min(float(w - 1), float(marker_pt[0])))))
                cy = int(round(max(0.0, min(float(h - 1), float(marker_pt[1])))))
            else:
                cx = int(round(max(0.0, min(1000.0, float(marker_pt[0]))) / 1000.0 * max(1, w - 1)))
                cy = int(round(max(0.0, min(1000.0, float(marker_pt[1]))) / 1000.0 * max(1, h - 1)))
            cw = min(w, int(roi_size))
            ch = min(h, int(roi_size))
            x0 = max(0, min(w - cw, cx - cw // 2))
            y0 = max(0, min(h - ch, cy - ch // 2))
            x1 = x0 + cw
            y1 = y0 + ch
            cropped = im.crop((x0, y0, x1, y1))
            buf = io.BytesIO()
            cropped.save(buf, format="JPEG", quality=82)
            roi_frame = ScreenFrame(
                jpeg_bytes=buf.getvalue(),
                width=cw,
                height=ch,
                seq=frame.seq,
                ts=frame.ts,
                mime_type="image/jpeg",
            )
            return roi_frame, (x0, y0, x1, y1)
    except Exception:
        return None, None


def crop_second_look_roi(
    frame: ScreenFrame | None,
    marker_pt: tuple[int, int] | None,
    *,
    crop_w: int = 480,
    crop_h: int = 270,
    zoom: float = 2.0,
    coord_space: str = "pixel",
    draw_guide: bool = False,
) -> tuple[ScreenFrame | None, tuple[int, int, int, int] | None]:
    """Crop a 480×270 region around `marker_pt` and upscale 2× (aligned to DeepSeek 14px grain)."""
    if frame is None or marker_pt is None or crop_w < 120 or crop_h < 90:
        return None, None
    try:
        with Image.open(io.BytesIO(frame.jpeg_bytes)) as raw_im:
            im = raw_im.convert("RGB")
            w, h = im.size
            if w <= crop_w and h <= crop_h:
                return None, None
            if coord_space == "pixel":
                cx = int(round(max(0.0, min(float(w - 1), float(marker_pt[0])))))
                cy = int(round(max(0.0, min(float(h - 1), float(marker_pt[1])))))
            else:
                cx = int(round(max(0.0, min(1000.0, float(marker_pt[0]))) / 1000.0 * max(1, w - 1)))
                cy = int(round(max(0.0, min(1000.0, float(marker_pt[1]))) / 1000.0 * max(1, h - 1)))
            cw = min(w, int(crop_w))
            ch = min(h, int(crop_h))
            x0 = max(0, min(w - cw, cx - cw // 2))
            y0 = max(0, min(h - ch, cy - ch // 2))
            x1 = x0 + cw
            y1 = y0 + ch
            cropped = im.crop((x0, y0, x1, y1))
            z = max(1.0, min(3.0, float(zoom)))
            out_w = max(14, int((cw * z) // 14) * 14)
            out_h = max(14, int((ch * z) // 14) * 14)
            if (out_w, out_h) != (cw, ch):
                cropped = cropped.resize((out_w, out_h), Image.Resampling.LANCZOS)
            if draw_guide:
                gx = int(round((cx - x0) * (out_w / float(max(1, cw)))))
                gy = int(round((cy - y0) * (out_h / float(max(1, ch)))))
                draw = ImageDraw.Draw(cropped)
                rad = 22
                draw.ellipse((gx - rad - 2, gy - rad - 2, gx + rad + 2, gy + rad + 2), outline=(255, 255, 255), width=2)
                draw.ellipse((gx - rad, gy - rad, gx + rad, gy + rad), outline=(235, 28, 28), width=3)
                for seg in (
                    (gx - rad - 12, gy, gx - rad - 1, gy),
                    (gx + rad + 1, gy, gx + rad + 12, gy),
                    (gx, gy - rad - 12, gx, gy - rad - 1),
                    (gx, gy + rad + 1, gx, gy + rad + 12),
                ):
                    draw.line(seg, fill=(255, 255, 255), width=4)
                    draw.line(seg, fill=(235, 28, 28), width=2)
            buf = io.BytesIO()
            cropped.save(buf, format="JPEG", quality=84)
            roi_frame = ScreenFrame(
                jpeg_bytes=buf.getvalue(),
                width=out_w,
                height=out_h,
                seq=frame.seq,
                ts=frame.ts,
                mime_type="image/jpeg",
            )
            return roi_frame, (x0, y0, x1, y1)
    except Exception:
        return None, None


def downscale_frame(frame: ScreenFrame, max_edge: int, jpeg_quality: int = 65) -> ScreenFrame:
    if max_edge <= 0 or max(frame.width, frame.height) <= max_edge:
        return frame
    try:
        with Image.open(io.BytesIO(frame.jpeg_bytes)) as im:
            im = im.convert("RGB")
            w, h = im.size
            if max(w, h) <= max_edge:
                return frame
            scale = max_edge / float(max(w, h))
            im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=jpeg_quality)
            return ScreenFrame(
                jpeg_bytes=buf.getvalue(),
                width=im.width,
                height=im.height,
                seq=frame.seq,
                ts=frame.ts,
                mime_type="image/jpeg",
                bounds=frame.bounds,
            )
    except Exception:
        return frame


def sample_motion_frames(
    frames: list[ScreenFrame],
    max_frames: int = 5,
) -> tuple[ScreenFrame | None, list[ScreenFrame]]:
    """Select up to `max_frames` chronological frames (`primary`, `extras`) for motion grounding."""
    if not frames:
        return None, []
    if len(frames) == 1 or max_frames <= 1:
        return frames[-1], []
    if len(frames) <= max_frames:
        picked = list(frames)
    else:
        indices = [round(i * (len(frames) - 1) / (max_frames - 1)) for i in range(max_frames)]
        seen: set[int] = set()
        picked = []
        for idx in indices:
            if idx not in seen:
                seen.add(idx)
                picked.append(frames[idx])
    compacted: list[ScreenFrame] = []
    for fr in picked[:-1]:
        c = downscale_frame(fr, 640, jpeg_quality=50)
        compacted.append(
            ScreenFrame(
                jpeg_bytes=c.jpeg_bytes,
                width=c.width,
                height=c.height,
                seq=fr.seq,
                ts=fr.ts,
                mime_type=c.mime_type,
                saved_path=fr.saved_path,
                bounds=fr.bounds,
            )
        )
    compacted.append(picked[-1])
    return compacted[0], compacted[1:]


def visual_diff_ratio(prev_jpg: bytes | None, curr_jpg: bytes) -> float:
    """Changed-tile fraction (0.0..1.0) masking top status bar and floating companion regions."""
    if prev_jpg is None:
        return 1.0
    if prev_jpg == curr_jpg:
        return 0.0
    try:
        import numpy as np

        with Image.open(io.BytesIO(prev_jpg)) as im_a, Image.open(io.BytesIO(curr_jpg)) as im_b:
            a = np.asarray(im_a.convert("L").resize((64, 36), Image.Resampling.BILINEAR), dtype=np.int16)
            b = np.asarray(im_b.convert("L").resize((64, 36), Image.Resampling.BILINEAR), dtype=np.int16)
        diff = np.abs(a - b)
        diff[0, :] = 0
        diff[int(36 * 0.76) :, int(64 * 0.22) : int(64 * 0.78)] = 0
        return float(np.count_nonzero(diff >= 15)) / float(35 * 64)
    except Exception:
        return 1.0
