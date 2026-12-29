"""Measure the V2.7 weights with the V2.6 operating point locked."""
import json
from collections import Counter
from pathlib import Path

import faiss
import numpy as np
from sklearn.metrics import f1_score

from leafy import LABELS
from leafy.cornell import records, write
from leafy.v2.compare25 import summarize
from leafy.v2.controller26 import decide, probabilities
from leafy.v2.download27 import OUT
from leafy.v2.inference26 import load
from leafy.v2.replay27 import folder
from leafy.v2.source24 import embeddings
from leafy.v2.tta25 import KEYS, cache_path
from leafy.v2.views24 import external

VERSIONS = ("v2", "v21", "v22", "v23", "v24", "v25", "v26", "v27")


def replay():
    faiss.omp_set_num_threads(2)
    photos = list(external())
    keys = [r["key"] for r in photos]
    profile, engine = load()
    evidence = engine.query(embeddings(photos), keys)
    old, ref = [{r["sha256"]:r for r in records(Path(f"experiments/v{v}/predictions.csv"))}
                for v in ("25", "26")]
    if len(keys) != 437 or len(set(keys)) != 437 or set(keys) != set(old) or set(old) != set(ref):
        raise ValueError("Unmatched inputs")
    rows = []
    for photo, e in zip(photos, evidence, strict=True):
        key = photo["key"]
        a, b = old[key], ref[key]
        row = {k:a[k] for k in ("file","sha256","truth","cohort",*VERSIONS[:-2])}
        if (any(a[k] != b[k] for k in ("truth","cohort","v25","file")) or
                a["truth"] != photo["record"]["truth"] or b["ood"] != e["state"]):
            raise ValueError(key)
        for version, dirs in (("v26", [cache_path(k) for k in KEYS]),
                              ("v27", [folder(i) for i in range(2)])):
            logits = [np.load(d/(key+".npy"), allow_pickle=False) for d in dirs]
            p = probabilities(logits, profile["temperatures"])
            dec = decide(p, e, profile)
            row[version] = dec["final"]
            row[version+"_reason"] = dec["reason"]
            for k, x in zip(KEYS, p):
                row[version+"_"+k] = LABELS[x.argmax()]
                row[version+"_"+k+"_confidence"] = float(x.max())
            if version == "v26":
                if dec["final"] != b["v26"] or dec["reason"] != b["reason"] or any(
                        row["v26_"+k] != a[k] for k in KEYS):
                    raise ValueError("Baseline replay diverged at " + key)
            else:
                row.update(ood=e["state"], rechecked=int(dec["rechecked"]),
                           without_review=decide(p,e,profile,recheck=False)["final"],
                           neighbors="|".join(n["label"] for n in e["neighbors"]))
        rows.append(row)
    return rows


def status(r,v):
    return "defer" if not r[v] else "correct" if r[v]==r["truth"] else "wrong"


def report(rows):
    sup = [r for r in rows if r["truth"] in LABELS]
    other = [r for r in rows if r["truth"] not in LABELS]
    if len(sup)!=412 or len(other)!=25 or any(r["truth"]!="apple_mosaic" for r in other):
        raise ValueError("Cohort mismatch")
    groups = {"supported":sup, "mosaic":other}
    for name in ("prior170","PlantDoc",*LABELS):
        groups[name] = [r for r in sup if name in (r["truth"],r["cohort"])]
    raw = [v+"_"+k for v in ("v26","v27") for k in KEYS]
    stats = {g:{v:summarize(group,v) for v in (*VERSIONS,"without_review",*raw)}
             for g,group in groups.items()}
    for v in raw:
        stats["supported"][v]["macro_f1"] = float(f1_score(
            [r["truth"] for r in sup], [r[v] for r in sup], labels=LABELS, average="macro"))
    lines = ["# Leafy V2.7 | 437-image regression report", "",
             "Both epoch-five checkpoints passed archive and weight hash checks, strict loading, validation ID and label checks, validation score reproduction and three sampled CPU logit checks per model.",
             "", "Four views per image. The comparison swaps the CNN weights only. It freezes the V2.6 temperatures, class thresholds, trust, seven-neighbor evidence, OOD gate and disagreement review. V2.6 labels and reasons were reproduced on all 437 hashes before scoring. No upload labels were used for fitting.",
             "", "## Supported cases", "",
             "Coverage counts issued diagnoses out of 412. Accuracy uses only issued diagnoses. Yield counts correct diagnoses out of 412. Mosaic deferrals are desirable and excluded from these denominators.",
             "", "| Version | Correct | Wrong | Deferred | Coverage | Accuracy | Yield | Mosaic deferred |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for v in VERSIONS:
        s = stats["supported"][v]
        lines.append(f"| V2.{v[2:] or '0'} | {s['correct']} | {s['wrong']} | {s['deferred']} | {s['coverage']:.1%} | {s['accuracy_issued']:.1%} | {s['correct']/412:.1%} | {stats['mosaic'][v]['deferred']}/25 |")
    lines.extend(["","## Individual CNNs before deferral","",
                  "Forced six-class predictions on all 412 supported images. Each class column gives correct predictions over its reference count.",
                  "", "| Weights | Accuracy | Macro-F1 | Healthy | Black rot | Rust | Scab | Mildew | Alternaria |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for v in raw:
        s = stats["supported"][v]
        cells = [f"{stats[g][v]['correct']}/{len(groups[g])}" for g in LABELS]
        lines.append(f"| {v} | {s['accuracy_issued']:.1%} | {s['macro_f1']:.3f} | "+" | ".join(cells)+" |")
    lines.extend(["","## Correct / wrong / deferred","","| Reference | Count | V2 | V2.6 | V2.7 |","|---|---:|---:|---:|---:|"])
    for g, group in groups.items():
        cells = [" / ".join(str(stats[g][v][k]) for k in ("correct","wrong","deferred")) for v in ("v2","v26","v27")]
        lines.append(f"| {g} | {len(group)} | "+" | ".join(cells)+" |")
    lines.extend(["","## Paired changes on supported images","","| V2.6 to V2.7 | Correct | Wrong | Deferred |","|---|---:|---:|---:|"])
    states = ("correct","wrong","defer")
    pairs = Counter((status(r,"v26"),status(r,"v27")) for r in sup)
    for x in states:
        lines.append(f"| {x} | "+" | ".join(str(pairs[x,y]) for y in states)+" |")
    lines.extend(["","## V2.7 decisions","","| Reason | Supported | Mosaic |","|---|---:|---:|"])
    for reason in sorted({r["v27_reason"] for r in rows}):
        lines.append(f"| {reason} | "+" | ".join(str(sum(r["v27_reason"]==reason for r in group)) for group in (sup,other))+" |")
    lines.extend(["","### Incorrect calls including unsupported images","","| File | Reference | V2.6 | V2.7 | Reason |","|---|---|---|---|---|"])
    for r in rows:
        if status(r,"v27")=="wrong":
            lines.append(f"| {r['file']} | {r['truth']} | {r['v26'] or 'defer'} | {r['v27']} | {r['v27_reason']} |")
    lines.extend(["","These uploads have informed earlier design choices. PlantDoc generic leaf labels are healthy proxies. Black rot and powdery mildew have only ten images each. Use a fresh orchard holdout before deployment. The frozen V2.6 calibration may transfer poorly to new weights. Refit on validation only before testing a revised controller.",
                  "", "See [predictions](predictions.csv), [metrics](metrics.json), [checkpoint verification](gpu_results.json) and [common validation](common_validation.json)."])
    findings = OUT / "findings.md"
    if findings.exists():
        lines.insert(2, findings.read_text(encoding="utf-8").strip()+"\n")
    (OUT/"comparison.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    (OUT/"metrics.json").write_text(json.dumps(stats,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    rows = replay()
    write(OUT/"predictions.csv",rows)
    report(rows)
