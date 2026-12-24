"""Download and verify the AISpeech ASR-1206 English model (pinned revision, hf-mirror).

Usage:
    .venv\\Scripts\\python.exe windows\\setup_aispeech.py [--dir PATH] [--install-deps]

Optional pip install (large: ~3.5 GB CUDA wheel):
    torch==2.8.0+cu128 from https://download.pytorch.org/whl/cu128
    transformers==5.26.0
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

try:
    import httpx
except ImportError:
    httpx = None  # type: ignore[assignment]

REPO = "AISpeech/aispeech-ASR-1206-hf"
REVISION = "39b01beffffe49f1c86a214d0d05341d6fbb903a"
BASE = f"https://hf-mirror.com/{REPO}/resolve/{REVISION}"
SUMS = {
    ".gitattributes": "fc517bf378d9f44f69897b4b0cbab2785792dc1718b64cc34b8bc923c38f4876",
    "LICENSE": "a44a6081c73ad75f0255bb2bb5cab74ef1829565a895a24e53a4f11290ab7655",
    "README.md": "8f0926cc6abe6df1b9af7d5a9a9174125b5f6634737a7959f296df953f96d3fe",
    "chat_template.jinja": "f50e6b694fbf4a683206e37869990d68333fe95d285730f084c838a34b0d98c2",
    "config.json": "be0128fac6da0acedf2e8542e67604a981ea86134973ac9b95008af785359602",
    "generation_config.json": "398a71e4ae35c3defc9936cea4980c1d38d4da03f99f4ac484264839b471b43c",
    "model.safetensors": "0f278fd48bb65972097d667c2903f1d47f6edf7237027ec65a6f7ee38ae30801",
    "processor_config.json": "bc0b230081b44e629dd5b9045b78495615c1831b4b9f4cffe97bd37e82a6156a",
    "tokenizer.json": "bd2a97b55c8f7f9c328c73ee9b9178771037e9f566dfca8e238a063d41cbac92",
    "tokenizer_config.json": "940657ec4b19a2486cd8f95d2967a7a2acbeb6064663ece8ab3833ec455530b3",
}
LARGE = "model.safetensors"
CHUNK = 32 * 1024 * 1024
WORKERS = 10
HEADERS = {"User-Agent": "yu-control-setup/1.0"}


def default_dest() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        return base / "MiniSkydive" / "models" / "aispeech-1206"
    return Path.home() / ".cache" / "skydive-agent" / "models" / "aispeech-1206"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(4 * 1024 * 1024):
            h.update(b)
    return h.hexdigest()


def download_small(dest: Path, name: str) -> None:
    dst = dest / name
    if dst.is_file() and sha256_file(dst) == SUMS[name]:
        print(f"[skip] {name}", flush=True)
        return
    tmp = dest / f".{name}.tmp"
    with httpx.Client(follow_redirects=True, timeout=120) as c:
        with c.stream("GET", f"{BASE}/{name}", headers=HEADERS) as r:
            r.raise_for_status()
            with tmp.open("wb") as f:
                for b in r.iter_bytes(256 * 1024):
                    f.write(b)
    if sha256_file(tmp) != SUMS[name]:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"checksum mismatch for {name}")
    tmp.replace(dst)
    print(f"[ok] {name}", flush=True)


def remote_size(name: str) -> int:
    with httpx.Client(follow_redirects=True, timeout=60) as c:
        with c.stream("GET", f"{BASE}/{name}", headers={"Range": "bytes=0-0", **HEADERS}) as r:
            r.raise_for_status()
            cr = r.headers.get("content-range", "")
            if "/" not in cr:
                raise RuntimeError(f"server did not return Content-Range for {name}")
            return int(cr.rsplit("/", 1)[1])


def fetch_chunk(idx: int, start: int, end: int, part: Path, expected: int) -> None:
    if part.is_file() and part.stat().st_size == expected:
        return
    last: Exception | None = None
    for attempt in range(1, 7):
        tmp = part.with_suffix(".tmp")
        try:
            got = 0
            with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(180.0, connect=30.0)) as c:
                with c.stream("GET", f"{BASE}/{LARGE}", headers={"Range": f"bytes={start}-{end}", **HEADERS}) as r:
                    if r.status_code != 206:
                        raise RuntimeError(f"HTTP {r.status_code} (expected 206)")
                    if not r.headers.get("content-range", "").startswith(f"bytes {start}-"):
                        raise RuntimeError("bad Content-Range")
                    with tmp.open("wb") as f:
                        for b in r.iter_bytes(512 * 1024):
                            f.write(b)
                            got += len(b)
            if got != expected:
                raise RuntimeError(f"short read {got}/{expected}")
            tmp.replace(part)
            return
        except Exception as exc:
            last = exc
            tmp.unlink(missing_ok=True)
            time.sleep(min(2 * attempt, 8))
    raise RuntimeError(f"chunk {idx} failed: {last}")


def download_large(dest: Path) -> None:
    dst = dest / LARGE
    if dst.is_file() and sha256_file(dst) == SUMS[LARGE]:
        print(f"[skip] {LARGE}", flush=True)
        return
    size = remote_size(LARGE)
    parts_dir = dest / f".{LARGE}.parts"
    parts_dir.mkdir(exist_ok=True)
    chunks = []
    for idx, start in enumerate(range(0, size, CHUNK)):
        end = min(size - 1, start + CHUNK - 1)
        chunks.append((idx, start, end, parts_dir / f"{idx:04d}.part", end - start + 1))
    done = 0
    lock = threading.Lock()
    t0 = time.time()
    print(f"[download] {LARGE}: {size / 1e9:.2f} GB, {len(chunks)} chunks, {WORKERS} workers", flush=True)

    def run(item):
        nonlocal done
        idx, start, end, part, expected = item
        fetch_chunk(idx, start, end, part, expected)
        with lock:
            done += 1
            if done % 8 == 0 or done == len(chunks):
                print(f"[progress] {done}/{len(chunks)} ({time.time() - t0:.0f}s)", flush=True)

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futs = [pool.submit(run, item) for item in chunks]
        for f in as_completed(futs):
            f.result()
    tmp = dest / ".model.safetensors.assemble"
    h = hashlib.sha256()
    with tmp.open("wb") as out:
        for _idx, _s, _e, part, _expected in chunks:
            data = part.read_bytes()
            h.update(data)
            out.write(data)
    if h.hexdigest() != SUMS[LARGE]:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"checksum mismatch for {LARGE}")
    tmp.replace(dst)
    for _idx, _s, _e, part, _expected in chunks:
        part.unlink(missing_ok=True)
    try:
        parts_dir.rmdir()
    except OSError:
        pass
    print(f"[ok] {LARGE} sha256 verified", flush=True)


def install_deps() -> None:
    py = sys.executable
    subprocess.check_call([py, "-m", "pip", "install", "torch==2.8.0+cu128", "--index-url", "https://download.pytorch.org/whl/cu128"])
    subprocess.check_call([py, "-m", "pip", "install", "transformers==5.26.0"])


def main() -> int:
    parser = argparse.ArgumentParser(description="Install the AISpeech ASR-1206 English model for 鱼control")
    parser.add_argument("--dir", default="", help="model directory (default: %%LOCALAPPDATA%%/MiniSkydive/models/aispeech-1206)")
    parser.add_argument("--install-deps", action="store_true", help="also pip install torch==2.8.0+cu128 and transformers==5.26.0")
    args = parser.parse_args()
    if httpx is None:
        print("httpx is required: .venv\\Scripts\\python.exe -m pip install httpx", file=sys.stderr)
        return 1
    dest = Path(args.dir).expanduser() if args.dir else default_dest()
    dest.mkdir(parents=True, exist_ok=True)
    for name in SUMS:
        if name != LARGE:
            download_small(dest, name)
    download_large(dest)
    print(f"[done] AISpeech ASR-1206 ready at {dest}", flush=True)
    if args.install_deps:
        install_deps()
    else:
        print("Dependencies: pip install torch==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128 && pip install transformers==5.26.0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
