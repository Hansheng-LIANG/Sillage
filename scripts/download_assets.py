#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "huggingface_hub[hf_xet]>=0.30.0",
#   "requests>=2.31.0",
# ]
# ///
"""
Resumable, multi-threaded asset & model downloader for Sillage.

Key guarantees:
- exFAT-safe: no symlinks (HF local_dir), pure sequential append to `.part` files.
- Never resets progress on network errors: large HTTP files use an ordered
  sliding-window multi-threaded Range downloader; small files use a Python
  Range-resume retry loop. Progress is persisted continuously on disk.
- Clean periodic status logs (percentage, downloaded GB, rolling MB/s, ETA).

Usage examples:
  # Preview everything to be downloaded
  uv run scripts/download_assets.py --dry-run

  # Download ALL (P0 + P1 + P2)
  uv run scripts/download_assets.py

  # Resume only remaining components
  uv run scripts/download_assets.py --only polyhaven openvdb blender isaac_assets
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Iterable

import requests


def _default_target_root() -> Path:
    assets_base = Path(
        os.environ.get("SILLAGE_ASSETS_DIR", str(Path.home() / ".cache" / "sillage" / "assets"))
    ).expanduser()
    return assets_base / "assets_raw"


DEFAULT_TARGET_ROOT = _default_target_root()
USER_AGENT = "Sillage-Asset-Downloader/1.0"

# Order: HF models/scenes -> small fast env/tool assets -> huge 150GB Isaac pack
ALL_COMPONENTS = (
    "qwen4",
    "grscenes",
    "polyhaven",
    "openvdb",
    "blender",
    "isaac_assets",
)

ISAAC_510_PARTS = [
    (
        "isaac-sim-assets-complete-5.1.0.001.zip",
        "https://downloads.isaacsim.nvidia.com/isaac-sim-assets-complete-5.1.0.001.zip",
        "0d1d98f46780d13bf83779c79360f883",
        53.69,
    ),
    (
        "isaac-sim-assets-complete-5.1.0.002.zip",
        "https://downloads.isaacsim.nvidia.com/isaac-sim-assets-complete-5.1.0.002.zip",
        "9a03f3a32a2962fce4f464fc784a9da9",
        53.69,
    ),
    (
        "isaac-sim-assets-complete-5.1.0.003.zip",
        "https://downloads.isaacsim.nvidia.com/isaac-sim-assets-complete-5.1.0.003.zip",
        "37ee649b2b35c6bc72958f12e625f862",
        42.91,
    ),
]

OPENVDB_FILES = [
    (
        "smoke2.vdb-1.0.0.zip",
        "https://artifacts.aswf.io/io/aswf/openvdb/models/smoke2.vdb/1.0.0/smoke2.vdb-1.0.0.zip",
    ),
    (
        "fire.vdb-1.0.0.zip",
        "https://artifacts.aswf.io/io/aswf/openvdb/models/fire.vdb/1.0.0/fire.vdb-1.0.0.zip",
    ),
]

BLENDER_URL = (
    "blender-4.2.3-linux-x64.tar.xz",
    "https://download.blender.org/release/Blender4.2/blender-4.2.3-linux-x64.tar.xz",
)

_thread_local = threading.local()
_log_lock = threading.Lock()


def get_session() -> requests.Session:
    sess = getattr(_thread_local, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update({"User-Agent": USER_AGENT})
        adapter = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32)
        sess.mount("http://", adapter)
        sess.mount("https://", adapter)
        _thread_local.session = sess
    return sess


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    with _log_lock:
        print(f"[{ts}] {msg}", flush=True)


def check_target_drive(target_root: Path, dry_run: bool) -> None:
    mount_check = target_root
    while not mount_check.exists() and mount_check != mount_check.parent:
        mount_check = mount_check.parent

    usage = shutil.disk_usage(mount_check)
    free_gb = usage.free / (1024**3)
    total_gb = usage.total / (1024**3)
    log(f"Target root: {target_root} (free: {free_gb:.1f} GB / {total_gb:.1f} GB)")
    if free_gb < 220 and not dry_run:
        log("[WARN] Less than 220 GB free on target drive.")

    if not dry_run:
        target_root.mkdir(parents=True, exist_ok=True)


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _probe_remote(url: str) -> tuple[int | None, bool]:
    sess = get_session()
    for attempt in range(5):
        try:
            r = sess.head(url, allow_redirects=True, timeout=20)
            if r.ok:
                cl = r.headers.get("Content-Length")
                size = int(cl) if cl and cl.isdigit() else None
                accept_ranges = "bytes" in r.headers.get("Accept-Ranges", "").lower()
                return size, accept_ranges
        except requests.RequestException:
            if attempt == 4:
                return None, False
            time.sleep(2 * (attempt + 1))
    return None, False


def _fetch_range_chunk(url: str, start: int, end: int, max_retries: int = 50) -> bytes:
    expected_len = end - start + 1
    headers = {"Range": f"bytes={start}-{end}"}
    for attempt in range(1, max_retries + 1):
        try:
            sess = get_session()
            with sess.get(url, headers=headers, stream=True, timeout=(15, 60)) as r:
                if r.status_code != 206:
                    raise RuntimeError(f"Expected HTTP 206, got {r.status_code}")
                buf = bytearray()
                for piece in r.iter_content(chunk_size=1024 * 1024):
                    if piece:
                        buf.extend(piece)
                if len(buf) != expected_len:
                    raise RuntimeError(
                        f"Short range read: got {len(buf)} bytes, expected {expected_len}"
                    )
                return bytes(buf)
        except Exception as e:
            if attempt >= max_retries:
                raise RuntimeError(
                    f"Range {start}-{end} failed after {max_retries} attempts: {e}"
                ) from e
            sleep_s = min(30, 2 * min(attempt, 10))
            if attempt in (1, 5, 15, 30):
                log(
                    f"    [RETRY {attempt}/{max_retries}] chunk {start//(1024*1024)}MB "
                    f"error ({e}), retrying in {sleep_s}s"
                )
            time.sleep(sleep_s)
    raise AssertionError("unreachable")


def _download_single_stream(
    url: str,
    part_path: Path,
    total_size: int | None,
    accept_ranges: bool,
    max_retries: int = 30,
    quiet: bool = False,
) -> None:
    for attempt in range(1, max_retries + 1):
        cur_size = part_path.stat().st_size if part_path.exists() else 0
        if total_size is not None and cur_size == total_size:
            return
        if total_size is not None and cur_size > total_size:
            part_path.unlink()
            cur_size = 0

        headers = {}
        mode = "wb"
        if cur_size > 0 and accept_ranges:
            headers["Range"] = f"bytes={cur_size}-"
            mode = "ab"

        try:
            sess = get_session()
            with sess.get(url, headers=headers, stream=True, timeout=(15, 60)) as r:
                if mode == "ab" and r.status_code == 200:
                    # Server ignored Range header; restart cleanly
                    mode = "wb"
                    cur_size = 0
                elif mode == "ab" and r.status_code == 416:
                    # Already complete
                    return
                r.raise_for_status()
                with part_path.open(mode) as f:
                    for piece in r.iter_content(chunk_size=1024 * 1024):
                        if piece:
                            f.write(piece)
                            cur_size += len(piece)
            if total_size is None or cur_size == total_size:
                return
            raise RuntimeError(f"Incomplete stream: {cur_size}/{total_size}")
        except Exception as e:
            if attempt >= max_retries:
                raise
            sleep_s = min(30, 2 * attempt)
            if not quiet:
                log(
                    f"  [RETRY {attempt}/{max_retries}] {part_path.name} at "
                    f"{cur_size / 1e6:.1f} MB ({e}), sleeping {sleep_s}s"
                )
            time.sleep(sleep_s)


def _download_range_multithreaded(
    url: str,
    part_path: Path,
    total_size: int,
    http_workers: int = 12,
    chunk_bytes: int = 8 * 1024 * 1024,
) -> None:
    """
    Ordered sliding-window multi-threaded Range downloader.

    - Writes strictly sequentially to `part_path` (exFAT-safe, zero pre-alloc).
    - Keeps up to `http_workers * 2` chunks in flight concurrently.
    - Resumes from exact `part_path.stat().st_size` after any interruption.
    """
    next_write = part_path.stat().st_size if part_path.exists() else 0
    if next_write > total_size:
        log(f"  [WARN] {part_path.name} larger than remote ({next_write} > {total_size}), resetting")
        part_path.unlink()
        next_write = 0

    if next_write > 0:
        log(
            f"  [RESUME] {part_path.name} from {next_write / 1e9:.2f} / "
            f"{total_size / 1e9:.2f} GB ({100.0 * next_write / total_size:.1f}%)"
        )

    window_slots = max(http_workers * 2, 16)
    next_submit = next_write
    in_flight: dict[concurrent.futures.Future, int] = {}
    completed_buf: dict[int, bytes] = {}

    session_start_bytes = next_write
    t_start = time.monotonic()
    last_log_t = t_start
    last_log_bytes = next_write

    with (
        part_path.open("ab") as out_f,
        concurrent.futures.ThreadPoolExecutor(max_workers=http_workers) as pool,
    ):

        def fill_window() -> None:
            nonlocal next_submit
            while next_submit < total_size and (len(in_flight) + len(completed_buf)) < window_slots:
                start = next_submit
                end = min(start + chunk_bytes - 1, total_size - 1)
                fut = pool.submit(_fetch_range_chunk, url, start, end)
                in_flight[fut] = start
                next_submit = end + 1

        fill_window()

        while next_write < total_size:
            if not in_flight:
                raise RuntimeError("No in-flight chunks remaining before EOF")
            done, _ = concurrent.futures.wait(
                in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED
            )
            for fut in done:
                chunk_start = in_flight.pop(fut)
                completed_buf[chunk_start] = fut.result()

            # Flush contiguous chunks in strict byte order
            wrote_any = False
            while next_write in completed_buf:
                data = completed_buf.pop(next_write)
                out_f.write(data)
                next_write += len(data)
                wrote_any = True
            if wrote_any:
                out_f.flush()

            fill_window()

            now = time.monotonic()
            if now - last_log_t >= 10.0 or next_write == total_size:
                dt_win = max(now - last_log_t, 1e-6)
                win_mb_s = (next_write - last_log_bytes) / dt_win / 1e6
                avg_mb_s = (next_write - session_start_bytes) / max(now - t_start, 1e-6) / 1e6
                pct = 100.0 * next_write / total_size
                rem_bytes = total_size - next_write
                eta_min = (rem_bytes / (avg_mb_s * 1e6) / 60.0) if avg_mb_s > 0.05 else 0.0
                log(
                    f"  [PROGRESS] {part_path.stem}: {pct:5.1f}% "
                    f"({next_write / 1e9:.2f}/{total_size / 1e9:.2f} GB) | "
                    f"now {win_mb_s:.2f} MB/s, avg {avg_mb_s:.2f} MB/s | "
                    f"ETA {eta_min:.0f} min"
                )
                last_log_t = now
                last_log_bytes = next_write


def http_download(
    url: str,
    dest: Path,
    expected_md5: str | None = None,
    verify_md5: bool = False,
    http_workers: int = 12,
    chunk_mb: int = 8,
    quiet: bool = False,
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    remote_size, accept_ranges = _probe_remote(url)

    part_path = dest.with_name(dest.name + ".part")

    # Check if final file is already completely downloaded
    if dest.exists():
        cur = dest.stat().st_size
        if remote_size is None or cur == remote_size:
            if not quiet:
                log(f"  [SKIP] Already complete ({cur / 1e9:.2f} GB): {dest.name}")
            if verify_md5 and expected_md5:
                log(f"  Verifying MD5 for {dest.name} ...")
                got = md5_file(dest)
                if got == expected_md5:
                    log(f"  [OK] MD5 verified: {dest.name}")
                    return
                log(f"  [WARN] MD5 mismatch ({got} != {expected_md5}), re-downloading {dest.name}")
                dest.unlink()
            else:
                return
        elif cur < remote_size and not part_path.exists():
            # Preserve sequential progress from legacy curl downloader as .part for resume
            log(
                f"  [MIGRATE] Preserving {cur / 1e9:.2f} GB partial file {dest.name} -> {part_path.name}"
            )
            os.replace(dest, part_path)
        else:
            log(
                f"  [CLEAN] Removing incomplete non-.part file {dest.name} "
                f"({cur / 1e6:.1f} MB != {remote_size / 1e6:.1f} MB)"
            )
            dest.unlink()
    if not quiet:
        size_str = f"{remote_size / 1e9:.2f} GB" if remote_size else "unknown size"
        log(f"  Downloading {dest.name} ({size_str}) -> {dest}")

    # Use multi-threaded sliding-window Range downloader for files >= 32 MB
    if remote_size is not None and accept_ranges and remote_size >= 32 * 1024 * 1024 and http_workers > 1:
        _download_range_multithreaded(
            url,
            part_path,
            total_size=remote_size,
            http_workers=http_workers,
            chunk_bytes=chunk_mb * 1024 * 1024,
        )
    else:
        _download_single_stream(
            url,
            part_path,
            total_size=remote_size,
            accept_ranges=accept_ranges,
            quiet=quiet,
        )

    if verify_md5 and expected_md5:
        log(f"  Verifying MD5 for {dest.name} ...")
        got = md5_file(part_path)
        if got != expected_md5:
            raise RuntimeError(f"MD5 mismatch for {dest.name}: expected {expected_md5}, got {got}")
        log(f"  [OK] MD5 verified: {dest.name}")

    os.replace(part_path, dest)
    if not quiet:
        log(f"  [DONE] {dest.name} ({dest.stat().st_size / 1e9:.2f} GB)")


def hf_download_repo(
    repo_id: str,
    repo_type: str,
    local_dir: Path,
    allow_patterns: list[str] | None = None,
    ignore_patterns: list[str] | None = None,
    max_workers: int = 8,
    token: str | None = None,
    dry_run: bool = False,
) -> None:
    log(f"[HF] {repo_type}: {repo_id} -> {local_dir}")
    if allow_patterns:
        log(f"     allow_patterns: {allow_patterns}")
    if dry_run:
        return
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit(
            "[ERROR] `huggingface_hub` is required to download HuggingFace repositories "
            "(qwen4 / grscenes). Install with `pip install huggingface_hub` or select "
            "`--polyhaven` / `--only polyhaven openvdb`."
        ) from exc
    local_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type=repo_type,
        local_dir=str(local_dir),
        allow_patterns=allow_patterns,
        ignore_patterns=ignore_patterns,
        max_workers=max_workers,
        token=token,
    )
    log(f"[HF] Done: {repo_id}")


def download_qwen4(target_root: Path, workers: int, token: str | None, dry_run: bool) -> None:
    log("=== [HF 1/2] Qwen/Qwen4-35B-A3B-FP8 (~60.2 GB, HF) ===")
    hf_download_repo(
        repo_id="Qwen/Qwen4-35B-A3B-FP8",
        repo_type="model",
        local_dir=target_root / "models" / "Qwen4-35B-A3B-FP8",
        max_workers=workers,
        token=token,
        dry_run=dry_run,
    )


def download_grscenes(
    target_root: Path,
    workers: int,
    token: str | None,
    dry_run: bool,
    commercial_only: bool = False,
) -> None:
    log("=== [HF 2/2] InternRobotics/GRScenes (GRScenes-100 + objects, ~75 GB, HF) ===")
    if commercial_only:
        allow = [
            "README.md",
            "scenes/GRScenes-100/commercial_scenes.zip",
            "objects/*",
            "objects/**",
        ]
    else:
        allow = [
            "README.md",
            "scenes/GRScenes-100/*",
            "objects/*",
            "objects/**",
        ]
    hf_download_repo(
        repo_id="InternRobotics/GRScenes",
        repo_type="dataset",
        local_dir=target_root / "scenes" / "GRScenes",
        allow_patterns=allow,
        max_workers=workers,
        token=token,
        dry_run=dry_run,
    )


def download_isaac_assets(
    target_root: Path,
    verify_md5: bool,
    http_workers: int,
    chunk_mb: int,
    dry_run: bool,
) -> None:
    log(
        f"=== [ISAAC] NVIDIA Isaac Sim 5.1.0 Complete Local Assets "
        f"(~150.3 GB, incl. People, {http_workers} threads) ==="
    )
    dest_dir = target_root / "isaac_sim_assets_5.1.0"
    for fname, url, md5_hex, size_gb in ISAAC_510_PARTS:
        log(f"  Part: {fname} (~{size_gb:.2f} GB, md5={md5_hex})")
        if not dry_run:
            http_download(
                url,
                dest_dir / fname,
                expected_md5=md5_hex,
                verify_md5=verify_md5,
                http_workers=http_workers,
                chunk_mb=chunk_mb,
            )


def _fetch_polyhaven_json(url: str) -> dict:
    r = get_session().get(url, timeout=25)
    r.raise_for_status()
    return r.json()


def download_polyhaven(
    target_root: Path,
    num_hdris: int,
    num_textures: int,
    dry_run: bool,
) -> None:
    log(
        f"=== [POLYHAVEN] CC0 HDRIs ({num_hdris}) + PBR Textures ({num_textures}) (~3-5 GB) ==="
    )
    hdri_dir = target_root / "env_assets" / "polyhaven_hdris"
    tex_dir = target_root / "env_assets" / "polyhaven_textures"

    hdri_categories = [
        ("indoor", max(1, int(num_hdris * 0.65))),
        ("sunrise-sunset", max(1, int(num_hdris * 0.20))),
        ("night", max(1, num_hdris - int(num_hdris * 0.65) - int(num_hdris * 0.20))),
    ]
    selected_hdris: list[str] = []
    seen_h: set[str] = set()
    for cat, quota in hdri_categories:
        assets = _fetch_polyhaven_json(f"https://api.polyhaven.com/assets?t=hdris&c={cat}")
        ranked = sorted(
            assets.items(), key=lambda kv: kv[1].get("download_count", 0), reverse=True
        )
        added = 0
        for aid, _ in ranked:
            if aid not in seen_h:
                seen_h.add(aid)
                selected_hdris.append(aid)
                added += 1
                if added >= quota:
                    break

    tex_categories = ["floor", "wall", "wood", "tiles", "concrete"]
    per_cat = max(1, num_textures // len(tex_categories))
    selected_textures: list[str] = []
    seen_t: set[str] = set()
    for cat in tex_categories:
        assets = _fetch_polyhaven_json(f"https://api.polyhaven.com/assets?t=textures&c={cat}")
        ranked = sorted(
            assets.items(), key=lambda kv: kv[1].get("download_count", 0), reverse=True
        )
        added = 0
        for aid, _ in ranked:
            if aid not in seen_t:
                seen_t.add(aid)
                selected_textures.append(aid)
                added += 1
                if added >= per_cat:
                    break

    log(f"  Selected {len(selected_hdris)} HDRIs and {len(selected_textures)} PBR texture sets.")
    if dry_run:
        log(f"  Sample HDRIs: {selected_hdris[:8]}")
        log(f"  Sample Textures: {selected_textures[:8]}")
        return

    hdri_dir.mkdir(parents=True, exist_ok=True)
    tex_dir.mkdir(parents=True, exist_ok=True)

    def fetch_one_hdri(aid: str) -> tuple[str, bool, str]:
        try:
            files = _fetch_polyhaven_json(f"https://api.polyhaven.com/files/{aid}")
            hdri_2k = files.get("hdri", {}).get("2k", {})
            entry = hdri_2k.get("exr") or hdri_2k.get("hdr")
            if not entry or "url" not in entry:
                return aid, False, "no 2k exr/hdr"
            ext = "exr" if "exr" in hdri_2k else "hdr"
            dest = hdri_dir / f"{aid}_2k.{ext}"
            http_download(entry["url"], dest, http_workers=1, quiet=True)
            return aid, True, dest.name
        except Exception as e:
            return aid, False, str(e)

    def fetch_one_tex(aid: str) -> tuple[str, bool, str]:
        try:
            files = _fetch_polyhaven_json(f"https://api.polyhaven.com/files/{aid}")
            asset_out = tex_dir / aid
            asset_out.mkdir(parents=True, exist_ok=True)
            count = 0
            for channel in ("Diffuse", "Rough", "nor_gl", "Displacement"):
                ch_2k = files.get(channel, {}).get("2k", {})
                entry = ch_2k.get("png") or ch_2k.get("jpg") or ch_2k.get("exr")
                if not entry or "url" not in entry:
                    continue
                fname = entry["url"].split("/")[-1]
                http_download(entry["url"], asset_out / fname, http_workers=1, quiet=True)
                count += 1
            return aid, True, f"{count} maps"
        except Exception as e:
            return aid, False, str(e)

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        ok_h = 0
        for idx, (aid, ok, info) in enumerate(pool.map(fetch_one_hdri, selected_hdris), 1):
            if ok:
                ok_h += 1
            else:
                log(f"  [WARN] HDRI {aid}: {info}")
            if idx % 10 == 0 or idx == len(selected_hdris):
                log(f"  [HDRI] {idx}/{len(selected_hdris)} done (ok={ok_h})")

        ok_t = 0
        for idx, (aid, ok, info) in enumerate(pool.map(fetch_one_tex, selected_textures), 1):
            if ok:
                ok_t += 1
            else:
                log(f"  [WARN] PBR {aid}: {info}")
            if idx % 10 == 0 or idx == len(selected_textures):
                log(f"  [PBR] {idx}/{len(selected_textures)} done (ok={ok_t})")


def download_openvdb(target_root: Path, dry_run: bool) -> None:
    log("=== [OPENVDB] Volumetric Smoke/Fire Samples (~53 MB) ===")
    dest_dir = target_root / "env_assets" / "openvdb"
    for fname, url in OPENVDB_FILES:
        log(f"  File: {fname}")
        if not dry_run:
            http_download(url, dest_dir / fname, http_workers=4)


def download_blender(target_root: Path, dry_run: bool) -> None:
    log("=== [BLENDER] Blender 4.2.3 LTS Linux x64 (~352 MB, for Infinigen) ===")
    fname, url = BLENDER_URL
    dest = target_root / "tools" / fname
    log(f"  File: {fname} -> {dest}")
    if not dry_run:
        http_download(url, dest, http_workers=8)


def write_manifest(target_root: Path, completed: Iterable[str]) -> None:
    out = target_root / "DOWNLOAD_MANIFEST.json"
    existing_completed: list[str] = []
    if out.exists():
        try:
            existing_completed = json.loads(out.read_text(encoding="utf-8")).get(
                "completed_components", []
            )
        except Exception:
            pass
    merged = list(dict.fromkeys([*existing_completed, *completed]))
    manifest = {
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "target_root": str(target_root),
        "completed_components": merged,
        "recommended_server_sync": (
            f'rsync -avhP "{target_root}/" "$REMOTE_HOST:$SILLAGE_ASSETS_DIR/assets_raw/"'
        ),
        "manual_optional_items": [
            "Adobe Mixamo (free account): download ~20 FBX characters + 15-20 animations into env_assets/mixamo_fbx/",
            "JangaFX free VDB smoke animations (optional): place into env_assets/openvdb/",
        ],
    }
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"Wrote manifest: {out}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download optional Sillage PBR, HDRI, OpenVDB, and 3D asset packs.")
    p.add_argument(
        "--target",
        "--out",
        dest="target",
        type=Path,
        default=DEFAULT_TARGET_ROOT,
        help=f"Target root directory (default: {DEFAULT_TARGET_ROOT})",
    )
    p.add_argument(
        "--only",
        nargs="+",
        choices=ALL_COMPONENTS,
        default=list(ALL_COMPONENTS),
        help="Subset of components to download (default: all).",
    )
    p.add_argument(
        "--polyhaven",
        action="store_true",
        help="Convenience shortcut for `--only polyhaven` (CC0 2K HDRIs + PBR textures).",
    )
    p.add_argument(
        "--grscenes-commercial-only",
        action="store_true",
        help="Only download GRScenes commercial_scenes.zip (~24 GB) + objects instead of all ~75 GB.",
    )
    p.add_argument("--num-hdris", type=int, default=40, help="Number of Poly Haven 2K HDRIs (default: 40).")
    p.add_argument(
        "--num-textures", type=int, default=40, help="Number of Poly Haven 2K PBR texture sets (default: 40)."
    )
    p.add_argument("--workers", type=int, default=8, help="Parallel workers for HF downloads (default: 8).")
    p.add_argument(
        "--http-workers",
        type=int,
        default=12,
        help="Parallel Range threads for large HTTP archives like Isaac assets (default: 12).",
    )
    p.add_argument(
        "--chunk-mb",
        type=int,
        default=8,
        help="Chunk size in MB for multi-threaded Range downloads (default: 8).",
    )
    p.add_argument(
        "--hf-endpoint",
        type=str,
        default=None,
        help="Optional HuggingFace endpoint/mirror (e.g., https://hf-mirror.com).",
    )
    p.add_argument(
        "--hf-token",
        type=str,
        default=os.environ.get("HF_TOKEN"),
        help="Optional HuggingFace token (not required for public Qwen4/GRScenes).",
    )
    p.add_argument(
        "--verify-md5",
        action="store_true",
        help="Verify MD5 checksums of Isaac Sim 5.1 asset archives.",
    )
    p.add_argument("--dry-run", action="store_true", help="Print download plan without downloading files.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.polyhaven:
        args.only = ["polyhaven"]
    if args.hf_endpoint:
        os.environ["HF_ENDPOINT"] = args.hf_endpoint
        log(f"Using HF_ENDPOINT={args.hf_endpoint}")

    check_target_drive(args.target, dry_run=args.dry_run)

    completed: list[str] = []
    for comp in args.only:
        if comp == "qwen4":
            download_qwen4(args.target, args.workers, args.hf_token, args.dry_run)
        elif comp == "grscenes":
            download_grscenes(
                args.target,
                args.workers,
                args.hf_token,
                args.dry_run,
                commercial_only=args.grscenes_commercial_only,
            )
        elif comp == "polyhaven":
            download_polyhaven(args.target, args.num_hdris, args.num_textures, args.dry_run)
        elif comp == "openvdb":
            download_openvdb(args.target, args.dry_run)
        elif comp == "blender":
            download_blender(args.target, args.dry_run)
        elif comp == "isaac_assets":
            download_isaac_assets(
                args.target,
                args.verify_md5,
                args.http_workers,
                args.chunk_mb,
                args.dry_run,
            )
        completed.append(comp)

    if not args.dry_run:
        write_manifest(args.target, completed)
    log("All requested tasks finished.")


if __name__ == "__main__":
    main()
