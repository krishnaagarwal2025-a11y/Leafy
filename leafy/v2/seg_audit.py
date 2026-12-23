"""Audit legacy vs disease-aware leaf segmentation across classes and source domains.

Measures mask coverage rate, foreground area fraction, border contact, and symptom
pixel retention (white powdery pixels, orange rust / brown necrotic pixels) so we
can verify that segmentation does NOT introduce a source or class shortcut.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from leafy.cornell import records, write
from leafy.v2.data import ROOT
from leafy.v2.segment import isolate_with_meta


def symptom_retention(rgb: np.ndarray, alpha: np.ndarray | None) -> dict:
    """Estimate fraction of bright-white (powdery) and warm-necrotic pixels retained inside mask."""
    import cv2

    if alpha is None:
        return {"powdery_ret": 1.0, "warm_ret": 1.0}
    fg = (alpha >= 128).astype(np.uint8)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    _, sat, val = cv2.split(hsv)
    hue = hsv[:, :, 0]
    # Look inside the central 70% box where the primary leaf resides.
    h, w = fg.shape
    y0, y1 = int(h * 0.15), int(h * 0.85)
    x0, x1 = int(w * 0.15), int(w * 0.85)
    fg_c = fg[y0:y1, x0:x1]
    powdery = (sat[y0:y1, x0:x1] <= 48) & (val[y0:y1, x0:x1] >= 125)
    warm = (hue[y0:y1, x0:x1] >= 5) & (hue[y0:y1, x0:x1] <= 36) & (sat[y0:y1, x0:x1] >= 40)
    p_ret = float((powdery & (fg_c == 1)).sum() / powdery.sum()) if powdery.sum() >= 50 else 1.0
    w_ret = float((warm & (fg_c == 1)).sum() / warm.sum()) if warm.sum() >= 50 else 1.0
    return {"powdery_ret": round(p_ret, 4), "warm_ret": round(w_ret, 4)}


def run_audit(manifest_path: Path, out_dir: Path, sample_per_group: int = 40, seed: int = 42):
    rows = records(manifest_path)
    # Audit train + validation only (never touch test labels for tuning).
    eligible = [r for r in rows if r["split"] in ("train", "validation", "val_v2")]
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in eligible:
        repo_short = "plantvillage" if "PlantVillage" in r.get("repo", "") else "appleleaf9"
        groups[(r["label"], repo_short)].append(r)

    chosen = []
    for key in sorted(groups):
        pool = list(groups[key])
        random.Random(f"{seed}:{key}").shuffle(pool)
        chosen.extend((key[0], key[1], r) for r in pool[:sample_per_group])

    print(f"Auditing {len(chosen)} images across {len(groups)} (label, domain) groups...", flush=True)
    out_rows = []
    summary = {}
    for mode in ("legacy", "adaptive"):
        by_key = defaultdict(list)
        strat_counts = Counter()
        for label, domain, r in chosen:
            img_path = ROOT / "raw" / r["path"]
            if not img_path.exists():
                continue
            with Image.open(img_path) as src:
                im = ImageOps.exif_transpose(src).convert("RGB")
                im.thumbnail((384, 384), Image.Resampling.LANCZOS)
            _, alpha, meta = isolate_with_meta(im, mode=mode)
            alpha_np = np.asarray(alpha) if alpha is not None else None
            ret = symptom_retention(np.asarray(im), alpha_np)
            strat_counts[meta["strategy"]] += 1
            rec = {
                "mode": mode,
                "path": r["path"],
                "label": label,
                "domain": domain,
                "applied": int(meta["applied"]),
                "strategy": meta["strategy"],
                "fg_frac": round(meta["fg_frac"], 4),
                **ret,
            }
            out_rows.append(rec)
            by_key[(label, domain)].append(rec)

        group_stats = {}
        domain_rates = defaultdict(list)
        label_rates = defaultdict(list)
        for (label, domain), recs in sorted(by_key.items()):
            app_rate = sum(x["applied"] for x in recs) / len(recs)
            avg_fg = float(np.mean([x["fg_frac"] for x in recs if x["applied"]])) if any(x["applied"] for x in recs) else 0.0
            avg_p = float(np.mean([x["powdery_ret"] for x in recs]))
            avg_w = float(np.mean([x["warm_ret"] for x in recs]))
            group_stats[f"{label}|{domain}"] = {
                "n": len(recs),
                "applied_rate": round(app_rate, 4),
                "mean_fg_frac": round(avg_fg, 4),
                "powdery_ret": round(avg_p, 4),
                "warm_ret": round(avg_w, 4),
            }
            domain_rates[domain].extend(x["applied"] for x in recs)
            label_rates[label].extend(x["applied"] for x in recs)

        all_app = [x["applied"] for x in out_rows if x["mode"] == mode]
        l_rates = {k: round(float(np.mean(v)), 4) for k, v in sorted(label_rates.items())}
        d_rates = {k: round(float(np.mean(v)), 4) for k, v in sorted(domain_rates.items())}
        summary[mode] = {
            "total_checked": len(all_app),
            "overall_applied_rate": round(float(np.mean(all_app)), 4) if all_app else 0.0,
            "by_domain_applied_rate": d_rates,
            "by_label_applied_rate": l_rates,
            "domain_gap_pp": round(100.0 * (max(d_rates.values()) - min(d_rates.values())), 2) if len(d_rates) >= 2 else 0.0,
            "class_gap_pp": round(100.0 * (max(l_rates.values()) - min(l_rates.values())), 2) if l_rates else 0.0,
            "strategies": dict(strat_counts),
            "groups": group_stats,
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    if out_rows:
        write(out_dir / "segmentation_audit.csv", out_rows)
    (out_dir / "segmentation_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def save_visual_grid(manifest_path: Path, out_path: Path, seed: int = 42):
    """Save a side-by-side comparison grid: Original | Legacy Mask | Adaptive Mask."""
    from PIL import ImageDraw

    rows = [r for r in records(manifest_path) if r["split"] == "train"]
    by_label = defaultdict(list)
    for r in rows:
        by_label[r["label"]].append(r)

    chosen = []
    for label in sorted(by_label):
        pool = by_label[label]
        random.Random(f"grid:{seed}:{label}").shuffle(pool)
        if pool:
            chosen.append(pool[0])
    if not chosen:
        return

    tile = 200
    cols = 3
    w = cols * tile
    h = len(chosen) * tile
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for row_i, r in enumerate(chosen):
        p = ROOT / "raw" / r["path"]
        if not p.exists():
            continue
        with Image.open(p) as src:
            im = ImageOps.exif_transpose(src).convert("RGB")
        im.thumbnail((tile, tile), Image.Resampling.LANCZOS)
        orig = ImageOps.pad(im, (tile, tile), color=(240, 240, 240))
        leg_im, leg_a, _ = isolate_with_meta(im, mode="legacy")
        ad_im, ad_a, ad_m = isolate_with_meta(im, mode="adaptive")
        leg = ImageOps.pad(leg_im, (tile, tile), color=(240, 240, 240))
        ad = ImageOps.pad(ad_im, (tile, tile), color=(240, 240, 240))
        y = row_i * tile
        canvas.paste(orig, (0, y))
        canvas.paste(leg, (tile, y))
        canvas.paste(ad, (2 * tile, y))
        draw.rectangle([2, y + 2, 160, y + 20], fill=(0, 0, 0))
        draw.text((6, y + 5), f"{r['label']}", fill=(255, 255, 255))
        draw.rectangle([tile + 2, y + 2, tile + 135, y + 20], fill=(0, 0, 0))
        draw.text((tile + 6, y + 5), f"legacy:{'ON' if leg_a is not None else 'SKIP'}", fill=(255, 200, 120))
        draw.rectangle([2 * tile + 2, y + 2, 2 * tile + 185, y + 20], fill=(0, 0, 0))
        draw.text((2 * tile + 6, y + 5), f"new:{ad_m['strategy'][:12]}", fill=(140, 255, 160))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, dpi=(150, 150))
    print(f"Saved visual comparison grid to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("experiments/v2/expanded/manifest_6class.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/v2/expanded"))
    parser.add_argument("--sample", type=int, default=40)
    parser.add_argument("--grid", action="store_true")
    args = parser.parse_args()
    run_audit(args.manifest, args.out_dir, sample_per_group=args.sample)
    if args.grid:
        save_visual_grid(args.manifest, args.out_dir / "segmentation_comparison.png")
