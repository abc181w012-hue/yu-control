#!/usr/bin/env python3
"""Convert a square app-icon artwork PNG/WebP/JPG into Windows multi-res .ico and Tauri 2 icon assets.

Features:
  - Automatic border-connected white-backdrop removal + edge fringe decontamination (safe for
    dark squircles with bright internal highlights — never punches holes inside the icon).
  - Tight bounding-box crop & centered square framing so icons look crisp and full-sized on
    Windows 10/11 Explorer, Taskbar, Alt+Tab, and System Tray.
  - Generates 7-resolution `icon.ico` (16, 24, 32, 48, 64, 128, 256) with subtle sharpening on
    small sizes (16/24/32px), plus `icon.png`, `32x32.png`, `128x128.png`, `128x128@2x.png`,
    dedicated `tray.png` (32x32), and `assets/yu-control-icon-master.png` (512x512).

Usage:
  .venv\\Scripts\\python.exe scripts\\build_windows_icon.py <path-to-icon.png>
  .venv\\Scripts\\python.exe scripts\\build_windows_icon.py   # auto-picks newest PNG in Downloads/Desktop
"""
from __future__ import annotations

import argparse
from collections import deque
import ctypes
import io
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
from typing import Sequence

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageGrab

REPO_ROOT = Path(__file__).resolve().parents[1]
ICONS_DIR = REPO_ROOT / "windows" / "yu-island" / "icons"
ASSETS_DIR = REPO_ROOT / "assets"
ICO_SIZES: tuple[int, ...] = (16, 24, 32, 48, 64, 128, 256)


def _auto_find_source() -> Path | None:
    """Locate an explicit icon source in assets/ or the newest downloaded PNG/WebP in Downloads/Desktop."""
    for ext in ("png", "webp", "jpg", "jpeg"):
        cand = ASSETS_DIR / f"icon-source.{ext}"
        if cand.is_file():
            return cand

    home = Path.home()
    candidates: list[tuple[float, Path]] = []
    for folder in (home / "Downloads", home / "Desktop", home / "Pictures"):
        if not folder.is_dir():
            continue
        for p in folder.iterdir():
            if not p.is_file():
                continue
            if p.suffix.lower() not in (".png", ".webp", ".jpg", ".jpeg"):
                continue
            try:
                candidates.append((p.stat().st_mtime, p))
            except OSError:
                continue
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def remove_white_outer_backdrop(im: Image.Image, white_thresh: int = 236) -> Image.Image:
    """Remove an opaque white/near-white border background via 4-connected flood-fill from image edges.

    Leaves already-transparent images untouched and preserves bright specular reflections inside the icon.
    """
    rgba = im.convert("RGBA")
    arr = np.array(rgba, dtype=np.uint8)
    h, w, _ = arr.shape

    corners = [arr[0, 0], arr[0, w - 1], arr[h - 1, 0], arr[h - 1, w - 1]]
    # If corners are already transparent, trust existing alpha channel
    if all(int(c[3]) < 16 for c in corners):
        return rgba

    # Only run white-backdrop keying when corners are bright near-white
    def _is_bg_pixel(r: int, g: int, b: int, a: int) -> bool:
        if a < 16:
            return True
        return r >= white_thresh and g >= white_thresh and b >= white_thresh and (max(r, g, b) - min(r, g, b)) <= 18

    if not all(_is_bg_pixel(int(c[0]), int(c[1]), int(c[2]), int(c[3])) for c in corners):
        return rgba

    # Border-connected flood fill over white/light-gray outer canvas (including soft shadow fringe)
    rgb_f = arr[:, :, :3].astype(np.int16)
    max_c = rgb_f.max(axis=2)
    min_c = rgb_f.min(axis=2)
    chroma = max_c - min_c
    # Candidate background mask: neutral gray/white pixels brighter than threshold
    bg_cand = (arr[:, :, 3] < 16) | ((min_c >= white_thresh) & (chroma <= 20))

    visited = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()
    for x in range(w):
        if bg_cand[0, x] and not visited[0, x]:
            visited[0, x] = True
            q.append((0, x))
        if bg_cand[h - 1, x] and not visited[h - 1, x]:
            visited[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(h):
        if bg_cand[y, 0] and not visited[y, 0]:
            visited[y, 0] = True
            q.append((y, 0))
        if bg_cand[y, w - 1] and not visited[y, w - 1]:
            visited[y, w - 1] = True
            q.append((y, w - 1))

    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and bg_cand[ny, nx]:
                visited[ny, nx] = True
                q.append((ny, nx))

    out = arr.copy()
    out[visited, 3] = 0

    # Softly decontaminate 2px outer anti-aliased fringe adjacent to removed white canvas
    bg_mask = visited
    for _pass in range(2):
        adj = np.zeros((h, w), dtype=bool)
        adj[1:, :] |= bg_mask[:-1, :]
        adj[:-1, :] |= bg_mask[1:, :]
        adj[:, 1:] |= bg_mask[:, :-1]
        adj[:, :-1] |= bg_mask[:, 1:]
        fringe = adj & (~bg_mask)
        if not np.any(fringe):
            break
        f_min = out[:, :, :3].min(axis=2)
        f_max = out[:, :, :3].max(axis=2)
        f_chroma = f_max.astype(np.int16) - f_min.astype(np.int16)
        # Neutral near-white fringe pixels from white-matte anti-aliasing -> ramp alpha down
        soft_white = fringe & (f_min >= 180) & (f_chroma <= 26)
        if np.any(soft_white):
            luma = (0.299 * out[soft_white, 0] + 0.587 * out[soft_white, 1] + 0.114 * out[soft_white, 2])
            new_alpha = np.clip((250.0 - luma) / (250.0 - 150.0) * 255.0, 0.0, 255.0).astype(np.uint8)
            out[soft_white, 3] = np.minimum(out[soft_white, 3], new_alpha)
            # Darken white-contaminated fringe RGB slightly so dark taskbar shows zero white halo
            scale = np.clip(new_alpha.astype(np.float32) / 255.0, 0.25, 1.0)[:, None]
            out[soft_white, :3] = (out[soft_white, :3].astype(np.float32) * scale).astype(np.uint8)
        bg_mask = bg_mask | (out[:, :, 3] < 24)

    return Image.fromarray(out, mode="RGBA")


def crop_and_frame_square(rgba: Image.Image, target_size: int, margin_ratio: float = 0.03) -> Image.Image:
    """Trim outer transparent padding and center the icon inside a square canvas."""
    alpha = rgba.getchannel("A")
    # Threshold alpha slightly so faint outer shadow pixels don't shrink the visible squircle
    tight_mask = alpha.point(lambda a: 255 if a >= 40 else 0)
    bbox = tight_mask.getbbox() or alpha.getbbox()
    if bbox:
        rgba = rgba.crop(bbox)

    bw, bh = rgba.size
    side = max(bw, bh, 1)
    pad_x = (side - bw) // 2
    pad_y = (side - bh) // 2
    sq = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    sq.paste(rgba, (pad_x, pad_y), rgba)

    margin = int(round(target_size * max(0.0, margin_ratio)))
    inner = max(1, target_size - 2 * margin)
    resized = sq.resize((inner, inner), Image.Resampling.LANCZOS)

    canvas = Image.new("RGBA", (target_size, target_size), (0, 0, 0, 0))
    canvas.paste(resized, (margin, margin), resized)
    return canvas


def render_crisp_size(master: Image.Image, size: int, *, for_tray: bool = False) -> Image.Image:
    """Downscale master artwork with tuned sharpening for small Windows icon sizes."""
    img = crop_and_frame_square(master, size, margin_ratio=0.0 if for_tray else 0.025)
    if size <= 32:
        # Subtle unsharp mask on RGB only so alpha edges stay smooth
        r, g, b, a = img.split()
        rgb = Image.merge("RGB", (r, g, b))
        rgb = rgb.filter(ImageFilter.UnsharpMask(radius=0.8, percent=70 if for_tray else 55, threshold=2))
        if for_tray:
            rgb = ImageEnhance.Contrast(rgb).enhance(1.06)
            rgb = ImageEnhance.Color(rgb).enhance(1.08)
        r2, g2, b2 = rgb.split()
        img = Image.merge("RGBA", (r2, g2, b2, a))
    return img


def save_multi_res_ico(master: Image.Image, out_path: Path, sizes: Sequence[int] = ICO_SIZES) -> None:
    """Write a standards-compliant multi-resolution Windows .ico (PNG-encoded frames inside ICO container)."""
    frames_png: list[tuple[int, bytes]] = []
    for sz in sorted(set(sizes)):
        frame = render_crisp_size(master, sz, for_tray=False)
        buf = io.BytesIO()
        frame.save(buf, format="PNG", optimize=True)
        frames_png.append((sz, buf.getvalue()))

    # ICONDIR header: reserved=0, type=1 (ICO), count=N
    header = struct.pack("<HHH", 0, 1, len(frames_png))
    entries = bytearray()
    payload = bytearray()
    offset = 6 + 16 * len(frames_png)

    for sz, png_bytes in frames_png:
        dim = 0 if sz >= 256 else sz
        # ICONDIRENTRY: width, height, colorCount, reserved, planes, bitCount, bytesInRes, imageOffset
        entries.extend(struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(png_bytes), offset))
        payload.extend(png_bytes)
        offset += len(png_bytes)

    out_path.write_bytes(header + bytes(entries) + bytes(payload))


def build_all_icons_from_image(
    raw: Image.Image,
    *,
    icons_dir: Path = ICONS_DIR,
    assets_dir: Path = ASSETS_DIR,
) -> dict[str, Path]:
    icons_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    matted = remove_white_outer_backdrop(raw)
    master_512 = crop_and_frame_square(matted, 512, margin_ratio=0.025)

    outputs: dict[str, Path] = {}
    ico_path = icons_dir / "icon.ico"
    save_multi_res_ico(master_512, ico_path, ICO_SIZES)
    outputs["icon.ico"] = ico_path

    png_specs = [
        ("icon.png", 256, False),
        ("32x32.png", 32, False),
        ("128x128.png", 128, False),
        ("128x128@2x.png", 256, False),
        ("tray.png", 32, True),
    ]
    for name, sz, is_tray in png_specs:
        out_p = icons_dir / name
        render_crisp_size(master_512, sz, for_tray=is_tray).save(out_p, format="PNG", optimize=True)
        outputs[name] = out_p

    master_out = assets_dir / "yu-control-icon-master.png"
    master_512.save(master_out, format="PNG", optimize=True)
    outputs["master.png"] = master_out
    return outputs


def build_all_icons(src_path: Path, *, icons_dir: Path = ICONS_DIR, assets_dir: Path = ASSETS_DIR) -> dict[str, Path]:
    with Image.open(src_path) as raw:
        return build_all_icons_from_image(raw, icons_dir=icons_dir, assets_dir=assets_dir)


def load_clipboard_image() -> Image.Image | None:
    """Return a PIL.Image if the Windows clipboard holds an image or a copied image file."""
    try:
        clip = ImageGrab.grabclipboard()
    except Exception:
        return None
    if isinstance(clip, Image.Image):
        return clip
    if isinstance(clip, list):
        for item in clip:
            p = Path(item)
            if p.is_file() and p.suffix.lower() in (".png", ".webp", ".jpg", ".jpeg", ".bmp"):
                with Image.open(p) as im:
                    return im.copy()
    return None


def refresh_windows_icon_cache(*, hard: bool = False) -> list[str]:
    """Refresh Windows Shell icon cache so Explorer & Taskbar display the updated .ico immediately.

    - Soft mode (default): broadcasts SHChangeNotify(SHCNE_ASSOCCHANGED) and runs `ie4uinit.exe -show`
      with zero Explorer flicker.
    - Hard mode (`hard=True`): stops `explorer.exe`, deletes `%LOCALAPPDATA%\\Microsoft\\Windows\\Explorer\\iconcache_*.db`
      & `thumbcache_*.db`, and relaunches `explorer.exe`.
    """
    actions: list[str] = []
    if sys.platform != "win32":
        return ["skipped (non-Windows)"]

    try:
        shcne_assocchanged = 0x08000000
        shcnf_idlist = 0x0000
        ctypes.windll.shell32.SHChangeNotify(shcne_assocchanged, shcnf_idlist, None, None)
        actions.append("SHChangeNotify(SHCNE_ASSOCCHANGED)")
    except Exception as exc:
        actions.append(f"SHChangeNotify failed: {exc}")

    for flag in ("-show", "-ClearIconCache"):
        r = subprocess.run(["ie4uinit.exe", flag], capture_output=True, text=True)
        if r.returncode == 0:
            actions.append(f"ie4uinit.exe {flag}")
            break

    if hard:
        local_app = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
        exp_cache_dir = local_app / "Microsoft" / "Windows" / "Explorer"
        legacy_db = local_app / "IconCache.db"
        subprocess.run(["taskkill", "/F", "/IM", "explorer.exe"], capture_output=True, text=True)
        time.sleep(0.8)
        removed = 0
        if legacy_db.is_file():
            try:
                legacy_db.unlink()
                removed += 1
            except OSError:
                pass
        if exp_cache_dir.is_dir():
            for pat in ("iconcache_*.db", "thumbcache_*.db"):
                for db in exp_cache_dir.glob(pat):
                    try:
                        db.unlink()
                        removed += 1
                    except OSError:
                        pass
        subprocess.Popen(["explorer.exe"])
        time.sleep(1.0)
        actions.append(f"hard-reset explorer.exe (deleted {removed} cache db files)")
    return actions


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Windows multi-res .ico and Tauri 2 icons for yu-island.")
    ap.add_argument("source", nargs="?", help="Path to source PNG/WebP/JPG icon artwork")
    ap.add_argument("--from-clipboard", action="store_true", help="Read icon artwork directly from Windows clipboard")
    ap.add_argument("--refresh-cache", action="store_true", help="Broadcast Windows Shell icon cache refresh")
    ap.add_argument("--hard-refresh-cache", action="store_true", help="Clear iconcache_*.db and restart explorer.exe")
    ap.add_argument("--only-refresh-cache", action="store_true", help="Only refresh Windows icon cache without rebuilding icons")
    args = ap.parse_args()

    if args.only_refresh_cache:
        acts = refresh_windows_icon_cache(hard=args.hard_refresh_cache)
        print("Icon cache refresh:", " | ".join(acts))
        return 0

    outputs: dict[str, Path]
    if args.from_clipboard:
        clip_img = load_clipboard_image()
        if clip_img is None:
            print("ERROR: No image found on clipboard. Right-click the icon and select 'Copy image' first.", file=sys.stderr)
            return 2
        outputs = build_all_icons_from_image(clip_img)
        print(f"Source: <clipboard {clip_img.size} {clip_img.mode}>")
    else:
        src = Path(args.source) if args.source else _auto_find_source()
        if src is None or not src.is_file():
            clip_img = load_clipboard_image()
            if clip_img is not None:
                outputs = build_all_icons_from_image(clip_img)
                print(f"Source: <clipboard {clip_img.size} {clip_img.mode}>")
            else:
                print(
                    "ERROR: No icon source file or clipboard image found. Copy the icon image or pass its path:\n"
                    "  .venv\\Scripts\\python.exe scripts\\build_windows_icon.py --from-clipboard\n"
                    "  .venv\\Scripts\\python.exe scripts\\build_windows_icon.py C:\\Users\\12286\\Downloads\\icon.png",
                    file=sys.stderr,
                )
                return 2
        else:
            outputs = build_all_icons(src)
            print(f"Source: {src}")

    for key, p in outputs.items():
        with Image.open(p) as chk:
            sizes_info = getattr(chk, "info", {}).get("sizes")
            extra = f" frames={sorted(sizes_info)}" if sizes_info else f" {chk.size}"
            print(f"  [OK] {key:14s} -> {p.relative_to(REPO_ROOT)} ({p.stat().st_size:,} B,{extra})")

    if args.refresh_cache or args.hard_refresh_cache:
        acts = refresh_windows_icon_cache(hard=args.hard_refresh_cache)
        print("Icon cache refresh:", " | ".join(acts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
