"""Leafy V2 production release asset registry, SHA-256 verification, and downloader.

Supports resolving assets from:
1. Local extracted Kaggle runs (`artifacts/v2/expanded_runs/`) when present.
2. Local release cache (`artifacts/v2/release/<tag>/`).
3. GitHub Release download (`https://github.com/<repo>/releases/download/<tag>/<asset>`)
   with strict SHA-256 integrity verification.

Requires zero optional dependencies (`cv2`, API keys, or secrets are never needed).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

REPOSITORY = "krishnaagarwal2025-a11y/Leafy"
RELEASE_TAG = "v2.0-kaggle-t4"
LOCAL_RUNS_ROOT = Path("artifacts/v2/expanded_runs")
CACHE_ROOT = Path("artifacts/v2/release") / RELEASE_TAG
MANIFEST_PATH = Path("experiments/v2/expanded/release_manifest.json")

# Logical asset name -> (release asset filename, local repo-relative fallback path)
BUNDLE_FILES: dict[str, tuple[str, str]] = {
    "convnext_tiny": (
        "convnext_tiny_6class_original.pt",
        "artifacts/v2/expanded_runs/6class_convnext_tiny_original/best.pt",
    ),
    "efficientnet_b3": (
        "efficientnet_b3_6class_original.pt",
        "artifacts/v2/expanded_runs/6class_efficientnet_b3_original/best.pt",
    ),
    "resnet18_masked": (
        "resnet18_6class_masked.pt",
        "artifacts/v2/expanded_runs/6class_resnet18_masked/best.pt",
    ),
    "clip_train": (
        "clip_train_v2.npy",
        "artifacts/v2/expanded_runs/retrieval_meta/clip_train.npy",
    ),
    "training_meta": (
        "training_v2.json",
        "artifacts/v2/expanded_runs/retrieval_meta/training.json",
    ),
    "pair_metrics": (
        "pair_metrics_v2.json",
        "artifacts/v2/expanded_runs/pair_eval/pair_metrics.json",
    ),
    "ood_calibration": (
        "ood_calibration_v2.json",
        "experiments/v2/expanded/final_artifacts/ood_calibration.json",
    ),
    "val_convnext_tiny": (
        "validation_convnext_tiny.json",
        "artifacts/v2/expanded_runs/6class_convnext_tiny_original/validation.json",
    ),
    "val_efficientnet_b3": (
        "validation_efficientnet_b3.json",
        "artifacts/v2/expanded_runs/6class_efficientnet_b3_original/validation.json",
    ),
    "val_resnet18_masked": (
        "validation_resnet18_masked.json",
        "artifacts/v2/expanded_runs/6class_resnet18_masked/validation.json",
    ),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checksum(path: Path, expected_sha256: str) -> bool:
    return path.is_file() and sha256_file(path) == expected_sha256.lower()


def load_release_manifest(manifest_path: Path = MANIFEST_PATH) -> dict:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Release manifest not found: {manifest_path}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def build_release_manifest(
    *,
    tag: str = RELEASE_TAG,
    repo: str = REPOSITORY,
    base_dir: Path = Path("."),
    out_path: Path = MANIFEST_PATH,
) -> dict:
    assets: dict[str, dict] = {}
    total_bytes = 0
    for key, (asset_name, rel_local) in BUNDLE_FILES.items():
        fp = base_dir / rel_local
        if not fp.is_file():
            raise FileNotFoundError(f"Missing bundle source file for {key}: {fp}")
        size = fp.stat().st_size
        digest = sha256_file(fp)
        total_bytes += size
        assets[key] = {
            "filename": asset_name,
            "size_bytes": size,
            "sha256": digest,
            "url": f"https://github.com/{repo}/releases/download/{tag}/{asset_name}",
            "local_fallback": rel_local,
        }
    manifest = {
        "repository": repo,
        "tag": tag,
        "total_bytes": total_bytes,
        "assets": assets,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _download_with_verify(url: str, dest: Path, expected_sha256: str, timeout: int = 180) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "leafy-v2-app/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    actual = sha256_file(tmp)
    if actual != expected_sha256.lower():
        tmp.unlink(missing_ok=True)
        raise ValueError(
            f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {actual}"
        )
    tmp.replace(dest)
    return dest


def resolve_asset(
    key: str,
    *,
    manifest: dict | None = None,
    cache_dir: Path = CACHE_ROOT,
    allow_download: bool = True,
) -> Path:
    """Return verified local path for a V2 production bundle asset."""
    if key not in BUNDLE_FILES:
        raise KeyError(f"Unknown V2 release asset key: {key}")
    asset_name, rel_local = BUNDLE_FILES[key]
    local_src = Path(rel_local)

    if manifest is None and MANIFEST_PATH.is_file():
        manifest = load_release_manifest(MANIFEST_PATH)
    info = manifest["assets"][key] if (manifest and key in manifest.get("assets", {})) else None
    expected_sha = info["sha256"] if info else None

    # 1. Prefer verified local extracted Kaggle output.
    if local_src.is_file():
        if expected_sha is None or verify_checksum(local_src, expected_sha):
            return local_src

    # 2. Check verified release cache.
    cached = cache_dir / asset_name
    if cached.is_file():
        if expected_sha is None or verify_checksum(cached, expected_sha):
            return cached
        cached.unlink(missing_ok=True)

    # 3. Download from pinned GitHub Release URL with SHA-256 verification.
    if allow_download and info is not None:
        return _download_with_verify(info["url"], cached, expected_sha)

    raise FileNotFoundError(
        f"V2 asset '{key}' ({asset_name}) not found locally and download disabled/unavailable."
    )
