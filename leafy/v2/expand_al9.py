"""Full AppleLeaf9 + PlantVillage dataset expansion, quality audit, and zero-leakage split builder.

Reads the locally downloaded pinned AppleLeaf9 zip archive (all 14,582 images) plus
screened PlantVillage apple photos (optional domain balancing), performs exact pixel
SHA-256 and 64-bit dHash (Hamming <= 4 across all 4 flip/mirror variants) screening
against:
  1. Frozen V1 AppleLeaf9 split (418 train / 90 val / 90 test)
  2. All 1,821 Cornell Plant Pathology 2020 images (pixel-hash fingerprint file)
  3. All previously kept additions (same-class duplicates removed; cross-class conflicts remove BOTH)

Produces reproducible manifests and audit stats under `experiments/v2/expanded/`:
  - manifest_6class.csv   (keeps V1 90 val & 90 test frozen + adds stratified val_v2/test_v2)
  - manifest_9class.csv   (adds brown_spot, grey_spot, mosaic with identical zero-leakage rules)
  - audit_summary.json    (exact counts removed, source breakdown, resolution/quality stats)
  - excluded_6class.json / excluded_9class.json
  - label_mapping.json

No raw image binaries are written to tracked directories.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from leafy import LABELS, SOURCE_LABELS
from leafy.cornell import fingerprint, records, write
from leafy.download import REPOSITORY, REVISION, blob_hash
from leafy.v2.data import ROOT, close_match, collect, field_hashes

ARCHIVE = ROOT / "archives/appleleaf9.zip"
OUT = Path("experiments/v2/expanded")

PV_REPO = "spMohanty/PlantVillage-Dataset"
PV_REV = "7f7ecc7e1eaca78107e3affe7cb5abd9427e139a"
PV_FOLDERS = {
    "Apple___healthy": "healthy",
    "Apple___Black_rot": "black_rot",
    "Apple___Cedar_apple_rust": "rust",
    "Apple___Apple_scab": "scab",
}

EXTRA_SOURCE_LABELS = {
    "Brown spot": "brown_spot",
    "Grey spot": "grey_spot",
    "Mosaic": "mosaic",
}

ALL_SOURCE_LABELS = {**SOURCE_LABELS, **EXTRA_SOURCE_LABELS}
LABELS_9 = (*LABELS, "brown_spot", "grey_spot", "mosaic")
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _inspect_bytes(raw: bytes, min_side: int = 64) -> dict | None:
    """Validate image integrity, compute pixel SHA, 4-variant dHash, and basic quality."""
    try:
        with Image.open(io.BytesIO(raw)) as src:
            src.load()
            if getattr(src, "is_animated", False):
                return {"error": "animated"}
            im = ImageOps.exif_transpose(src).convert("RGB")
            w, h = im.size
            if min(w, h) < min_side:
                return {"error": "low_res", "width": w, "height": h}
            if max(w, h) > 8 * min(w, h):
                return {"error": "extreme_aspect", "width": w, "height": h}
        pixel, hashes = fingerprint(raw)
        return {
            "pixel_sha": pixel,
            "dhash": f"{hashes[0]:016x}",
            "variants": hashes,
            "width": w,
            "height": h,
        }
    except Exception:
        return {"error": "corrupted"}


def _hamming_screen(variants: list[int], refs_arr: np.ndarray) -> bool:
    """Vectorized 64-bit dHash Hamming distance <= 4 check across 4 flip/mirror variants."""
    if refs_arr.size == 0:
        return False
    # Fast bitwise popcount using lookup table for uint8 bytes.
    for v in variants:
        xor = np.bitwise_xor(refs_arr, np.uint64(v))
        b = xor.view(np.uint8).reshape(-1, 8)
        dist = POPCOUNT[b].sum(axis=1)
        if np.any(dist <= 4):
            return True
    return False


POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def screen_fast(
    base: list[dict],
    additions: list[dict],
    field_refs: list[int],
) -> tuple[list[dict], list[dict]]:
    """Leakage-free screening identical in semantics to `data.screen`, vectorized for ~15k images."""
    v1_pixels = {r["pixel_sha"] for r in base}
    v1_hashes = np.array([int(r["dhash"], 16) for r in base], dtype=np.uint64)
    cornell_hashes = np.array(field_refs, dtype=np.uint64)

    keep: list[dict] = []
    keep_pixels: dict[str, list[int]] = {}
    keep_labels: list[str] = []
    keep_paths: list[str] = []
    excluded: list[dict] = []
    conflicts: set[str] = set()

    # Maintain chunked numpy array for fast vectorized checks against already-kept additions.
    kept_arr = np.empty(0, dtype=np.uint64)
    dirty_buf: list[int] = []

    def flush():
        nonlocal kept_arr, dirty_buf
        if dirty_buf:
            kept_arr = np.concatenate([kept_arr, np.array(dirty_buf, dtype=np.uint64)])
            dirty_buf = []

    for r in additions:
        variants = r.pop("variants")
        reason = None
        if r.get("error"):
            excluded.append({"path": r["path"], "label": r["label"], "repo": r["repo"], "reason": r["error"]})
            continue
        if r["pixel_sha"] in v1_pixels or _hamming_screen(variants, v1_hashes):
            reason = "v1_overlap"
        elif _hamming_screen(variants, cornell_hashes):
            reason = "cornell_overlap"
        else:
            if r["pixel_sha"] in keep_pixels:
                for idx in keep_pixels[r["pixel_sha"]]:
                    if keep_labels[idx] != r["label"]:
                        conflicts.add(keep_paths[idx])
                        reason = "conflict"
                    elif not reason:
                        reason = "duplicate"
            else:
                if len(dirty_buf) >= 256:
                    flush()
                # Check committed array + small dirty buffer.
                hit_idxs: list[int] = []
                if kept_arr.size:
                    for v in variants:
                        xor = np.bitwise_xor(kept_arr, np.uint64(v))
                        b = xor.view(np.uint8).reshape(-1, 8)
                        idx_arr = np.flatnonzero(POPCOUNT[b].sum(axis=1) <= 4)
                        if idx_arr.size:
                            hit_idxs.extend(idx_arr.tolist())
                base_offset = kept_arr.size
                for j, hv in enumerate(dirty_buf):
                    if any((v ^ hv).bit_count() <= 4 for v in variants):
                        hit_idxs.append(base_offset + j)
                for idx in set(hit_idxs):
                    if keep_labels[idx] != r["label"]:
                        conflicts.add(keep_paths[idx])
                        reason = "conflict"
                    elif not reason:
                        reason = "duplicate"

        if reason:
            excluded.append({"path": r["path"], "label": r["label"], "repo": r["repo"], "reason": reason})
        else:
            item = dict(**r, split="train")
            new_idx = len(keep)
            keep.append(item)
            keep_pixels.setdefault(r["pixel_sha"], []).append(new_idx)
            h0 = int(r["dhash"], 16)
            dirty_buf.append(h0)
            keep_labels.append(r["label"])
            keep_paths.append(r["path"])

    excluded.extend(
        {"path": p, "label": "conflict_removed", "repo": "multiple", "reason": "conflict"}
        for p in sorted(conflicts)
    )
    cleaned_keep = [r for r in keep if r["path"] not in conflicts]
    return base + cleaned_keep, excluded


def _extract_and_inspect_al9(extract_dir: Path, seed: int = 42, cap_per_class: dict[str, int] | None = None) -> tuple[list[dict], list[dict]]:
    """Inspect AppleLeaf9 images from local zip archive OR resumable parallel raw download.

    Always prioritizes 100% of rare classes (`alternaria_leaf_spot`, `powdery_mildew`,
    `healthy`, `brown_spot`, `grey_spot`, `mosaic`). Reuses any local copies in
    `data/raw/appleleaf9` or `../Leafy/data/raw/appleleaf9`.
    """
    from leafy.download import fetch

    v1_base = records(Path("results/data/processed/manifest.csv"))
    v1_blobs = {r["blob_sha"] for r in v1_base}
    payload_items: list[tuple[str, str, bytes]] = []
    skipped_v1_blob: set[str] = set()

    if ARCHIVE.exists():
        try:
            with zipfile.ZipFile(ARCHIVE) as zf:
                prefix = zf.namelist()[0].split("/")[0] + "/"
                by_class: dict[str, list[tuple[str, str]]] = defaultdict(list)
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    rel = info.filename[len(prefix) :] if info.filename.startswith(prefix) else info.filename
                    if "/" not in rel:
                        continue
                    folder, _ = rel.split("/", 1)
                    if folder not in ALL_SOURCE_LABELS or Path(rel).suffix.lower() not in EXTS:
                        continue
                    by_class[ALL_SOURCE_LABELS[folder]].append((info.filename, rel))
                for label in sorted(by_class):
                    items = sorted(by_class[label], key=lambda x: x[1])
                    cap = (cap_per_class or {}).get(label)
                    if cap is not None and len(items) > cap:
                        random.Random(f"{seed}:{label}").shuffle(items)
                        items = items[:cap]
                    for arc_name, rel in items:
                        data = zf.read(arc_name)
                        if blob_hash(data) in v1_blobs:
                            skipped_v1_blob.add(rel)
                            continue
                        payload_items.append((label, rel, data))
        except zipfile.BadZipFile:
            print(f"Warning: {ARCHIVE} is incomplete/corrupt; falling back to resumable raw download.", flush=True)
            payload_items = []

    if not payload_items:
        print("Using resumable parallel AppleLeaf9 download (Git blob SHA-1 verified)...", flush=True)
        tree_cache = ROOT / "archives/al9_tree.json"
        if tree_cache.exists():
            tree = json.loads(tree_cache.read_text(encoding="utf-8"))
        else:
            tree = json.loads(fetch(f"https://api.github.com/repos/{REPOSITORY}/git/trees/{REVISION}?recursive=1"))
            if tree.get("truncated"):
                raise ValueError("Truncated AppleLeaf9 tree")
            tree_cache.parent.mkdir(parents=True, exist_ok=True)
            tree_cache.write_text(json.dumps(tree), encoding="utf-8")

        by_class_tree: dict[str, list[dict]] = defaultdict(list)
        for item in tree["tree"]:
            if item["type"] != "blob" or "/" not in item["path"]:
                continue
            folder, _ = item["path"].split("/", 1)
            if folder not in ALL_SOURCE_LABELS or Path(item["path"]).suffix.lower() not in EXTS:
                continue
            by_class_tree[ALL_SOURCE_LABELS[folder]].append(item)

        to_acquire: list[dict] = []
        for label in sorted(by_class_tree):
            items = sorted(by_class_tree[label], key=lambda x: x["path"])
            cap = (cap_per_class or {}).get(label)
            if cap is not None and len(items) > cap:
                random.Random(f"{seed}:{label}").shuffle(items)
                items = items[:cap]
            for it in items:
                if it["sha"] in v1_blobs:
                    skipped_v1_blob.add(it["path"])
                    continue
                ext = Path(it["path"]).suffix.lower()
                to_acquire.append(
                    {
                        "path": f"{label}/{it['sha']}{ext}",
                        "label": label,
                        "repo": REPOSITORY,
                        "source_path": it["path"],
                        "source_revision": REVISION,
                        "blob_sha": it["sha"],
                    }
                )
        # Copy any cached files from sibling V1 checkout first.
        sibling_raw = Path("../Leafy/data/raw/appleleaf9")
        reused = 0
        for r in to_acquire:
            dest = extract_dir / r["path"]
            if dest.exists() and blob_hash(dest.read_bytes()) == r["blob_sha"]:
                continue
            alt = sibling_raw / r["path"]
            if alt.exists() and blob_hash(alt.read_bytes()) == r["blob_sha"]:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(alt.read_bytes())
                reused += 1
        print(f"Prepared {len(to_acquire)} AppleLeaf9 targets (reused {reused} from V1 cache). Downloading missing...", flush=True)
        collect(to_acquire)
        print(f"Inspecting {len(to_acquire)} downloaded AppleLeaf9 images...", flush=True)

        def proc_file(r):
            p = extract_dir / r["path"]
            data = p.read_bytes()
            if blob_hash(data) != r["blob_sha"]:
                raise ValueError(f"Blob mismatch: {r['path']}")
            info = _inspect_bytes(data)
            row = dict(r)
            if info is None or info.get("error"):
                row.update(error=(info or {}).get("error", "corrupted"), pixel_sha="", dhash="", variants=[], width=0, height=0)
            else:
                row.update(info)
            return row

        out_rows = []
        with ThreadPoolExecutor(8) as pool:
            for i, row in enumerate(pool.map(proc_file, to_acquire), 1):
                out_rows.append(row)
                if i % 1000 == 0:
                    print(f"  inspected {i}/{len(to_acquire)}", flush=True)
        print(f"Skipped {len(skipped_v1_blob)} exact V1 blob matches before screening.", flush=True)
        return out_rows, v1_base

    print(f"Inspecting {len(payload_items)} AppleLeaf9 images from zip archive...", flush=True)

    def process(item):
        label, rel, data = item
        sha = blob_hash(data)
        ext = Path(rel).suffix.lower()
        rel_path = f"{label}/{sha}{ext}"
        info = _inspect_bytes(data)
        row = {
            "path": rel_path,
            "label": label,
            "repo": REPOSITORY,
            "source_path": rel,
            "source_revision": REVISION,
            "blob_sha": sha,
        }
        if info is None or info.get("error"):
            row.update(error=(info or {}).get("error", "corrupted"), pixel_sha="", dhash="", variants=[], width=0, height=0)
            return row, None
        row.update(info)
        return row, (extract_dir / rel_path, data)

    out_rows = []
    writes: list[tuple[Path, bytes]] = []
    with ThreadPoolExecutor(8) as pool:
        for i, (row, witem) in enumerate(pool.map(process, payload_items), 1):
            out_rows.append(row)
            if witem is not None:
                writes.append(witem)
            if i % 1000 == 0:
                print(f"  inspected {i}/{len(payload_items)}", flush=True)

    for dest, data in writes:
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)

    print(f"Skipped {len(skipped_v1_blob)} exact V1 blob matches before screening.", flush=True)
    return out_rows, v1_base


def _load_existing_pv(base_pv_manifest: Path) -> list[dict]:
    """Reuse already-screened PlantVillage entries from phase2 manifest and optionally top up healthy."""
    rows = records(base_pv_manifest)
    pv_rows = [r for r in rows if r.get("repo") == PV_REPO]
    # Make sure their images exist under data/v2/raw/
    missing = [r for r in pv_rows if not (ROOT / "raw" / r["path"]).exists()]
    if missing:
        print(f"Downloading {len(missing)} existing Phase 2 PlantVillage images...", flush=True)
        collect(missing)
    inspected = []
    for r in pv_rows:
        raw = (ROOT / "raw" / r["path"]).read_bytes()
        info = _inspect_bytes(raw)
        item = {
            "path": r["path"],
            "label": r["label"],
            "repo": PV_REPO,
            "source_path": r["source_path"],
            "source_revision": r["source_revision"],
            "blob_sha": r["blob_sha"],
        }
        if info and not info.get("error"):
            item.update(info)
        else:
            item.update(error="corrupted", pixel_sha="", dhash="", variants=[], width=0, height=0)
        inspected.append(item)
    return inspected


def _fetch_extra_pv(targets: dict[str, int], existing_blobs: set[str], seed: int = 42) -> list[dict]:
    """Download extra PlantVillage images for requested classes (e.g. healthy, rust, scab, black_rot)."""
    from leafy.download import fetch

    if not any(v > 0 for v in targets.values()):
        return []
    url = f"https://api.github.com/repos/{PV_REPO}"
    tree = json.loads(fetch(f"{url}/contents/raw/color?ref={PV_REV}"))
    to_fetch: list[dict] = []
    for folder, label in PV_FOLDERS.items():
        need = targets.get(label, 0)
        if need <= 0:
            continue
        sha = next(x["sha"] for x in tree if x["name"] == folder)
        files = json.loads(fetch(f"{url}/git/trees/{sha}"))
        if files["truncated"]:
            raise ValueError(f"Incomplete PV tree for {folder}")
        pool = [
            x
            for x in files["tree"]
            if Path(x["path"]).suffix.lower() in EXTS and x["sha"] not in existing_blobs
        ]
        pool.sort(key=lambda x: x["path"])
        rng = random.Random(f"pv:{seed}:{label}")
        rng.shuffle(pool)
        for x in pool[:need]:
            ext = Path(x["path"]).suffix.lower()
            to_fetch.append(
                {
                    "path": f"{label}/{x['sha']}{ext}",
                    "label": label,
                    "repo": PV_REPO,
                    "source_path": f"raw/color/{folder}/{x['path']}",
                    "source_revision": PV_REV,
                    "blob_sha": x["sha"],
                }
            )
    if to_fetch:
        print(f"Fetching {len(to_fetch)} extra PlantVillage images: {Counter(r['label'] for r in to_fetch)}", flush=True)
        collect(to_fetch)
    inspected = []
    def proc(r):
        raw = (ROOT / "raw" / r["path"]).read_bytes()
        info = _inspect_bytes(raw)
        item = dict(r)
        if info and not info.get("error"):
            item.update(info)
        else:
            item.update(error="corrupted", pixel_sha="", dhash="", variants=[], width=0, height=0)
        return item
    with ThreadPoolExecutor(8) as pool:
        inspected = list(pool.map(proc, to_fetch))
    return inspected


def _balanced_cap(rows: list[dict], base_len: int, max_per_class: dict[str, int], seed: int = 42, pv_share: float = 0.25) -> list[dict]:
    """Keep all frozen V1 rows plus up to max_per_class TOTAL train-eligible images per class.

    For classes with both AppleLeaf9 (field) and PlantVillage (studio) rows, intentionally
    blend ~`pv_share` PlantVillage studio images alongside AppleLeaf9 field images so that
    a uniform studio background does NOT become an exclusive class shortcut for `healthy`!
    """
    base = rows[:base_len]
    additions = rows[base_len:]
    by_cls: dict[str, list[dict]] = defaultdict(list)
    for r in additions:
        by_cls[r["label"]].append(r)

    base_train_counts = Counter(r["label"] for r in base if r["split"] == "train")
    kept = list(base)
    for label in sorted(by_cls):
        cap = max_per_class.get(label)
        pool = by_cls[label]
        if cap is None:
            kept.extend(pool)
            continue
        room = max(0, cap - base_train_counts[label])
        al9 = [r for r in pool if r["repo"] == REPOSITORY]
        pv = [r for r in pool if r["repo"] != REPOSITORY]
        rng = random.Random(f"cap:{seed}:{label}")
        rng.shuffle(al9)
        rng.shuffle(pv)
        if pv:
            want_pv = min(len(pv), int(round(room * pv_share)))
            want_al9 = min(len(al9), room - want_pv)
            rem = room - (want_pv + want_al9)
            if rem > 0 and len(pv) > want_pv:
                extra_pv = min(rem, len(pv) - want_pv)
                want_pv += extra_pv
                rem -= extra_pv
            if rem > 0 and len(al9) > want_al9:
                want_al9 += min(rem, len(al9) - want_al9)
            chosen = al9[:want_al9] + pv[:want_pv]
        else:
            chosen = al9[:room]
        kept.extend(chosen)
    return kept


def _assign_v2_splits(rows: list[dict], base_len: int, labels: tuple[str, ...], seed: int = 42) -> list[dict]:
    """Create a larger stratified V2 split (`split_v2`) without leaking frozen V1 val/test.

    Rules:
    - V1 `validation` (90) stays `split='validation'` and `split_v2='validation'`
    - V1 `test` (90) stays `split='test'` and `split_v2='test'`
    - V1 `train` (418) stays `split='train'` and `split_v2='train'`
    - New images are split ~70% train / 15% val_v2 / 15% test_v2 (capped per class so
      minority classes like alternaria_leaf_spot retain plenty of training images, while
      val_v2/test_v2 reach ~100-150 images/class for well-represented classes!).
    - Any image placed in `val_v2` or `test_v2` has `split='val_v2'` or `split='test_v2'`
      so standard `split == 'train'` training NEVER sees ANY validation or test image!
    """
    out = []
    for i, r in enumerate(rows):
        nr = dict(r)
        nr.setdefault("repo", REPOSITORY)
        nr.setdefault("width", "")
        nr.setdefault("height", "")
        if i < base_len:
            nr["split_v2"] = nr["split"]
            nr["is_v1"] = "1"
        else:
            nr["is_v1"] = "0"
            nr["split_v2"] = "train"
        out.append(nr)

    by_cls = defaultdict(list)
    for i in range(base_len, len(out)):
        by_cls[out[i]["label"]].append(i)

    for label in labels:
        idxs = by_cls[label]
        if not idxs:
            continue
        rng = random.Random(f"split_v2:{seed}:{label}")
        rng.shuffle(idxs)
        n_total_label = sum(1 for r in out if r["label"] == label)
        # Target ~15% val and ~15% test of total (including the 15 V1 val & 15 V1 test).
        v1_val = sum(1 for r in out[:base_len] if r["label"] == label and r["split"] == "validation")
        v1_test = sum(1 for r in out[:base_len] if r["label"] == label and r["split"] == "test")
        add_val = max(0, min(135, round(n_total_label * 0.15) - v1_val))
        add_test = max(0, min(135, round(n_total_label * 0.15) - v1_test))
        # Ensure at least 60% of additions stay in train.
        max_holdout = max(0, int(len(idxs) * 0.35))
        if add_val + add_test > max_holdout:
            add_val = max_holdout // 2
            add_test = max_holdout - add_val
        for j in idxs[:add_val]:
            out[j]["split"] = "val_v2"
            out[j]["split_v2"] = "validation"
        for j in idxs[add_val : add_val + add_test]:
            out[j]["split"] = "test_v2"
            out[j]["split_v2"] = "test"
    return out


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def build(args):
    OUT.mkdir(parents=True, exist_ok=True)
    # 1. Inspect ALL AppleLeaf9 images (up to generous cap for giant classes to stay fast & balanced,
    #    taking 100% of rare classes: alternaria_leaf_spot, powdery_mildew, healthy, brown_spot, grey_spot, mosaic).
    al9_caps = None if args.all_al9 else {
        "scab": 1800,
        "black_rot": 1800,
        "rust": 1800,
    }
    al9_rows, v1_base = _extract_and_inspect_al9(ROOT / "raw", seed=42, cap_per_class=al9_caps)
    # Normalize V1 base rows with consistent fields.
    base_norm = []
    for r in v1_base:
        base_norm.append(
            {
                **r,
                "repo": r.get("repo", REPOSITORY),
                "width": "",
                "height": "",
            }
        )

    # 2. Reuse Phase 2 PlantVillage images + fetch extra healthy/black_rot/rust/scab PV for balance.
    pv_existing = _load_existing_pv(Path("experiments/v2/phase2/manifest.csv"))
    existing_pv_blobs = {r["blob_sha"] for r in pv_existing}
    pv_extra = _fetch_extra_pv(
        {
            "healthy": args.pv_healthy,
            "black_rot": args.pv_black_rot,
            "rust": args.pv_rust,
            "scab": args.pv_scab,
        },
        existing_pv_blobs,
        seed=42,
    )

    # 3. Screen 6-class pool (prioritize AL9 rare classes, then PV + remaining AL9).
    al9_6 = [r for r in al9_rows if r["label"] in LABELS]
    field_refs = field_hashes()
    print(f"\nScreening {len(al9_6) + len(pv_existing) + len(pv_extra)} candidates for 6-class expansion...", flush=True)
    # Make sure we don't mutate original dicts shared with 9-class run.
    cand_6 = [dict(r, variants=list(r["variants"])) for r in (al9_6 + pv_existing + pv_extra)]
    kept_6, excl_6 = screen_fast(base_norm, cand_6, field_refs)
    print("6-class post-screen counts (all kept):", Counter(r["label"] for r in kept_6), flush=True)
    print("6-class exclusion reasons:", Counter(r["reason"] for r in excl_6), flush=True)

    # Cap over-represented classes cleanly so classes remain well-balanced toward 1,000-1,400/class.
    cap_6 = {
        "healthy": args.max_per_class,
        "black_rot": args.max_per_class,
        "rust": args.max_per_class,
        "scab": args.max_per_class,
        "powdery_mildew": args.max_per_class,
        "alternaria_leaf_spot": args.max_per_class,
    }
    balanced_6 = _balanced_cap(kept_6, len(base_norm), cap_6, seed=42)
    final_6 = _assign_v2_splits(balanced_6, len(base_norm), LABELS, seed=42)

    # 4. Screen 9-class pool (adds brown_spot, grey_spot, mosaic with identical zero-leakage rules).
    al9_extra_3 = [r for r in al9_rows if r["label"] in EXTRA_SOURCE_LABELS.values()]
    print(f"\nScreening {len(al9_extra_3)} candidates for 9-class taxonomy expansion...", flush=True)
    cand_extra_3 = [dict(r, variants=list(r["variants"])) for r in al9_extra_3]
    # Screen the 3 new classes against the entire balanced_6 + Cornell + within-new-classes!
    kept_9, excl_extra_3 = screen_fast(balanced_6, cand_extra_3, field_refs)
    # Assign v2 splits to the 3 new classes independently, preserving ALL final_6 split assignments!
    final_6_map = {r["path"]: r for r in final_6}
    final_9 = list(final_6)
    new_only = [dict(r, width=r.get("width", ""), height=r.get("height", ""), is_v1="0") for r in kept_9[len(balanced_6):]]
    by_new = defaultdict(list)
    for i, r in enumerate(new_only):
        by_new[r["label"]].append(i)
    for label, idxs in by_new.items():
        rng = random.Random(f"split_v2:42:{label}")
        rng.shuffle(idxs)
        n_val = max(15, round(len(idxs) * 0.15))
        n_test = max(15, round(len(idxs) * 0.15))
        for j in idxs:
            new_only[j]["split"] = "train"
            new_only[j]["split_v2"] = "train"
        for j in idxs[:n_val]:
            new_only[j]["split"] = "val_v2"
            new_only[j]["split_v2"] = "validation"
        for j in idxs[n_val : n_val + n_test]:
            new_only[j]["split"] = "test_v2"
            new_only[j]["split_v2"] = "test"
    final_9.extend(new_only)

    # 5. Enforce strict zero-leakage assertions before writing!
    for name, rows in [("6class", final_6), ("9class", final_9)]:
        seen_px = set()
        for r in rows:
            assert r["pixel_sha"] not in seen_px, f"Duplicate pixel_sha in {name}: {r['path']}"
            seen_px.add(r["pixel_sha"])
        train_px = {r["pixel_sha"] for r in rows if r["split"] == "train"}
        holdout_px = {r["pixel_sha"] for r in rows if r["split"] != "train"}
        assert not (train_px & holdout_px), f"Leakage detected in {name}!"
        assert len([r for r in rows if r["split"] == "validation"]) == 90
        assert len([r for r in rows if r["split"] == "test"]) == 90

    fieldnames = [
        "path", "label", "split", "split_v2", "is_v1", "repo",
        "source_path", "source_revision", "blob_sha", "pixel_sha", "dhash", "width", "height",
    ]
    def normalize_out(rows):
        return [{k: r.get(k, "") for k in fieldnames} for r in rows]

    m6_path = OUT / "manifest_6class.csv"
    m9_path = OUT / "manifest_9class.csv"
    write(m6_path, normalize_out(final_6))
    write(m9_path, normalize_out(final_9))
    (OUT / "excluded_6class.json").write_text(json.dumps(excl_6, indent=2), encoding="utf-8")
    (OUT / "excluded_extra3.json").write_text(json.dumps(excl_extra_3, indent=2), encoding="utf-8")

    mapping = {
        "source_repository": REPOSITORY,
        "source_revision": REVISION,
        "supplementary_repository": PV_REPO,
        "supplementary_revision": PV_REV,
        "core_6_classes": {k: v for k, v in SOURCE_LABELS.items()},
        "expanded_9_classes": {k: v for k, v in ALL_SOURCE_LABELS.items()},
        "notes": {
            "Frogeye leaf spot": "Leaf-spot symptom of apple black rot (Botryosphaeria obtusa), per Penn State Extension.",
            "Brown spot": "Marssonina blotch / brown spot (new research class in 9-class taxonomy).",
            "Grey spot": "Grey leaf spot (new research class in 9-class taxonomy).",
            "Mosaic": "Apple mosaic virus (new research class in 9-class taxonomy).",
        },
    }
    (OUT / "label_mapping.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")

    def summarize(rows, labels):
        return {
            "total": len(rows),
            "by_split": dict(Counter(r["split"] for r in rows)),
            "by_split_v2": dict(Counter(r["split_v2"] for r in rows)),
            "by_label_total": {l: sum(1 for r in rows if r["label"] == l) for l in labels},
            "by_label_train": {l: sum(1 for r in rows if r["label"] == l and r["split"] == "train") for l in labels},
            "by_label_val_v2": {l: sum(1 for r in rows if r["label"] == l and r["split_v2"] == "validation") for l in labels},
            "by_label_test_v2": {l: sum(1 for r in rows if r["label"] == l and r["split_v2"] == "test") for l in labels},
            "by_label_and_repo_train": {
                l: dict(Counter(r["repo"] for r in rows if r["label"] == l and r["split"] == "train"))
                for l in labels
            },
        }

    summary = {
        "manifest_6class_sha256": _sha256_file(m6_path),
        "manifest_9class_sha256": _sha256_file(m9_path),
        "cornell_excluded_count": len(field_refs),
        "excluded_6class_reasons": dict(Counter(r["reason"] for r in excl_6)),
        "excluded_6class_by_label_reason": dict(
            sorted(Counter(f"{r['label']}:{r['reason']}" for r in excl_6).items())
        ),
        "excluded_extra3_reasons": dict(Counter(r["reason"] for r in excl_extra_3)),
        "excluded_extra3_by_label_reason": dict(
            sorted(Counter(f"{r['label']}:{r['reason']}" for r in excl_extra_3).items())
        ),
        "dataset_6class": summarize(final_6, LABELS),
        "dataset_9class": summarize(final_9, LABELS_9),
    }
    (OUT / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== EXPANSION SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-al9", action="store_true", help="Inspect all 14,582 AppleLeaf9 images without pre-capping")
    parser.add_argument("--max-per-class", type=int, default=1400, help="Target max images per class (excl. frozen V1 val/test)")
    parser.add_argument("--pv-healthy", type=int, default=1100)
    parser.add_argument("--pv-black-rot", type=int, default=250)
    parser.add_argument("--pv-rust", type=int, default=90)
    parser.add_argument("--pv-scab", type=int, default=250)
    build(parser.parse_args())
