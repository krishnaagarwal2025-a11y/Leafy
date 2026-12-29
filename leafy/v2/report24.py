"""Build the frozen comparison from image-level predictions, without tuning."""
from collections import Counter
from pathlib import Path
from math import sqrt
import json
from leafy import LABELS
from leafy.cornell import records
from leafy.v2.field24 import OUT
from leafy.v2.features23 import KEYS

versions=dict(v2="V2",v21="V2.1",v22="V2.2",v23="V2.3",v24="V2.4")
names=dict(zip(LABELS,["Healthy","Black rot","Rust","Scab","Powdery mildew","Alternaria"]))
rows=records(OUT/"replay_predictions.csv")
known=[r for r in rows if r["truth"] in LABELS]
unknown=[r for r in rows if r["truth"] not in LABELS]
assert len(rows)==len({r["sha256"] for r in rows})==437 and len(known)==412
assert {r["truth"] for r in unknown}=={"apple_mosaic"}
assert all(r[v] in (*LABELS,"") for r in rows for v in versions)


def outcome(r,v):
    return "D" if not r[v] else "C" if r[v]==r["truth"] else "W"


def counts(group,v):
    c=Counter(outcome(r,v) for r in group)
    return c["C"],c["W"],c["D"]


def pct(x,n):
    return f"{x/n:.1%}" if n else "—"


def ci(x,n):
    if not n:return "—"
    z=1.96
    p=x/n
    mid=(p+z*z/(2*n))/(1+z*z/n)
    d=z*sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return f"{max(0,mid-d):.1%}–{min(1,mid+d):.1%}"


def score(group,v):
    a,b,d=counts(group,v)
    return [a,b,d,pct(a+b,len(group)),pct(a,a+b),pct(a,len(group))]


def table(headers,body):
    def line(row):return "| "+" | ".join(map(str,row))+" |"
    return "\n".join([line(headers),line(["---"]*len(headers)),*map(line,body)])


def subset(key,value):
    return [r for r in known if r[key]==value]


def transition(v):
    pairs=Counter((outcome(r,v),outcome(r,"v24")) for r in known)
    return [pairs[x,y] for x,y in ["CC","WC","DC","CW","WW","DW","CD","WD","DD"]]


def summary():
    print(table(["Version","Correct","Wrong","Review","Coverage","Accuracy issued","Correct/input","Mosaic rejected"],
        [[name,*score(known,v),counts(unknown,v)[2]] for v,name in versions.items()]))
    print(table(["Class",*versions.values()],[[name,*["/".join(map(str,counts(subset("truth",l),v))) for v in versions]] for l,name in names.items()]))
    for c in ("prior170","PlantDoc"):
        group=subset("cohort",c)
        print(c,score(group,"v24"),Counter(r["reason"] for r in group))
    print("transitions",transition("v23"),transition("v2"))
    for v in KEYS:
        print(v,score(known,v),[counts(subset("truth",l),v)[0] for l in LABELS])
    print("mistakes",[(r["file"],r["truth"],r["v24"]) for r in known if outcome(r,"v24")=="W"])
    print("gate",Counter((r["reason"],r[KEYS[0]]==r[KEYS[1]]==r["truth"]) for r in known))
    print("uncertainty",ci(*[sum(outcome(r,"v24")=="C" for r in known),sum(bool(r["v24"]) for r in known)]))





def sections():
    head=["Version","Correct","Wrong","Deferred","Coverage","Accuracy issued","Correct/input"]
    yield "## Decisions across all five versions"
    yield table(head+["95% interval","Mosaic rejected"],[
        [name,*score(known,v),ci(counts(known,v)[0],412-counts(known,v)[2]),str(counts(unknown,v)[2])+"/25"]
        for v,name in versions.items()])
    yield ("Coverage counts images that received a diagnosis. Accuracy issued divides correct answers by all issued answers. "
           "Correct/input uses all 412 supported images, so it reflects the cost of deferring. "
           "The 95% Wilson intervals describe accuracy among issued answers only. Repeated sources and proxy labels limit interpretation. "
           "For unsupported mosaic the desired outcome is review. No mosaic image is included in the six-class accuracy calculations.")
    yield "## Where the decisions changed"
    for c,title in [("prior170","Earlier uploads · 145 supported images"),("PlantDoc","PlantDoc · 267 supported images")]:
        group=subset("cohort",c)
        yield "### "+title
        yield table(head,[[name,*score(group,v)] for v,name in versions.items()])
    yield "### Paired outcomes on the same 412 photos"
    yield ("Read each pair from the older version to V2.4. C means correct, W means wrong and D means deferred. "
           "For example, W → D counts earlier mistakes now sent for review.")
    yield table(["Baseline","C → C","W → C","D → C","C → W","W → W","D → W","C → D","W → D","D → D"],
                [[name,*transition(v)] for v,name in list(versions.items())[:-1]])
    yield "## Results by true class"
    yield "Each cell lists **correct / wrong / deferred**. Black rot and mildew have only ten cases each."
    yield table(["Class","Images",*versions.values()],[[name,len(subset("truth",l)),*[" / ".join(map(str,counts(subset("truth",l),v))) for v in versions]] for l,name in names.items()])
    yield "### V2.4 error analysis"
    yield table(["True class","Correct","Wrong","Deferred","Coverage","Accuracy issued","Correct/input"],
                [[name,*score(subset("truth",l),"v24")] for l,name in names.items()])
    errors=[r for r in known if outcome(r,"v24")=="W"]
    if errors:
        yield table(["File","Dataset","Reference","Issued","ConvNeXt confidence","EfficientNet confidence"],
            [[r["file"],r["cohort"],names[r["truth"]],names[r["v24"]],*[f"{float(r[k+'_confidence']):.2%}" for k in KEYS]] for r in errors])
    yield "## What the individual CNNs recognized"
    yield ("Both CNNs ran on every photo for diagnosis of failures, including images that the V2.4 decision rule would stop at the gate. "
           "These are forced predictions with no deferral. The counts below are correct predictions by true class. "
           "The earlier CNNs used four views and V2.4 uses one, so the comparison also reflects preprocessing.")
    reference={r["sha256"]:r for r in records(Path("../output/Leafy22-predictions.csv"))}
    raw=[]
    for prefix,label in (("original_","V2"),("tuned_","V2.2"),("","V2.4")):
        for k,title in zip(KEYS,["ConvNeXt","EfficientNet"]):
            def pred(r):return reference[r["sha256"]][prefix+k] if prefix else r[k]
            hits=[sum(pred(r)==l for r in subset("truth",l)) for l in LABELS]
            f1=[2*h/(len(subset("truth",l))+sum(pred(r)==l for r in known)) for l,h in zip(LABELS,hits)]
            raw.append([label+" "+title,*hits, str(sum(hits))+"/412",pct(sum(hits),412),pct(sum(f1),6)])
    yield table(["Model",*names.values(),"Correct","Accuracy","Macro-F1"],raw)
    yield "### V2.4 forced predictions by true class"
    for k,title in zip(KEYS,["ConvNeXt-Tiny","EfficientNet-B3"]):
        yield "#### "+title
        yield table(["Reference ↓ / prediction →",*names.values()],[[name,*[sum(r[k]==p for r in subset("truth",l)) for p in LABELS]] for l,name in names.items()])
    yield "## Deferral audit"
    yield ("The frozen gate checks CLIP similarity and the margin over a separate negative reference bank. "
           "The remaining photos must have matching CNN labels with both temperature-scaled confidences at least 90%. "
           "Each image appears once under its first stopping point.")
    stages=["outside_reference_distribution","disagreement","low_confidence","retain"]
    yield table(["Slice","Outside reference","Disagreement","Low confidence","Issued"],
        [[title,*[sum(r["reason"]==s for r in group) for s in stages]] for title,group in
         [("Earlier supported",subset("cohort","prior170")),("PlantDoc",subset("cohort","PlantDoc")),("All supported",known),("Mosaic",unknown)]])
    def ungated(r):
        return r[KEYS[0]] if r[KEYS[0]]==r[KEYS[1]] and min(float(r[k+"_confidence"]) for k in KEYS)>=.9 else ""
    for r in rows:r["ungated"]=ungated(r)
    yield "### Effect of the gate with the same CNNs and confidence rule"
    yield table(head+["Mosaic rejected"],[[title,*score(known,v),counts(unknown,v)[2]] for title,v in [("Gate bypassed","ungated"),("Frozen gate","v24")]])
    yield ("The bypass is a diagnostic counterfactual. The production app was unchanged. The replay was never used to adjust thresholds during this run.")
    yield "## Verification and limits"
    yield ("The downloaded ZIP contained both checkpoints, histories, validation logits and the exact training manifest. "
           "The model names, six-label order, parent hashes, archive hash, selected epochs, validation IDs, targets and recorded Colab histories matched. "
           "Validation macro-F1 was recomputed from all 1,040 saved outputs per model. Three validation images per checkpoint were recomputed locally and agreed within absolute and relative tolerances of 0.001.")
    gpu=json.loads((OUT/"gpu_results.json").read_text())
    yield table(["Checkpoint","Epoch","Field macro-F1","Original macro-F1","Temperature"],
        [[name,g["epoch"],pct(g["history"][g["epoch"]]["field"],1),pct(g["history"][g["epoch"]]["v2"],1),round(g["temperature"],4)] for name,g in gpu.items()])
    yield ("The 228 field validation photos exclude black rot. The original validation set includes 812 photos. Both sets informed checkpoint selection. "
           "The 437-image replay is also a previously examined collection. Its results cannot establish performance on independent orchards. "
           "PlantDoc’s 89 generic apple-leaf labels are healthy proxies and may include fruit or mixed scenes. Some Alternaria photos may share capture sessions with the field extension.")
    yield ("The project’s original label mapping treats Frogeye leaf spot as black rot. The negative bank contains 42 images labeled frog_eye_leaf_spot. "
           "Review this overlap before interpreting rejection as detection of a novel disease. The 25 mosaic cases measure rejection of one unsupported condition only.")
    yield ("Each replay image matched its original SHA-256. V2 through V2.3 use saved decisions joined by image hash. "
           "V2.4 uses the verified weights and cached CLIP embeddings for those same files, with the frozen 6,334 known and 114 negative references. "
           "Lossless padded inputs were prepared separately for memory efficiency. The replay is local and does not measure live Streamlit upload behavior.")

def publish():
    import markdown
    previous=records(Path("../output/Leafy22-summary.csv"))
    for r in previous:
        if r["cohort"]=="All supported" and r["label"]=="all":
            assert counts(known,r["model"])==tuple(int(r[k]) for k in ("correct","wrong","deferred"))
    prior=json.loads(Path("experiments/v23/regression.json").read_text())
    for label in LABELS:
        assert counts(subset("truth",label),"v23")==tuple(prior[label]["v23"][k] for k in ("correct","wrong","deferred"))
    assert all(sum(transition(v))==412 for v in versions)
    assert sum(int(r["blocked"]) for r in known)==351 and all(int(r["blocked"]) for r in unknown)
    title="# Leafy V2.4 · Real-world comparison"
    intro=(OUT/"findings.md").read_text(encoding="utf-8")
    text="\n\n".join([title,intro,*sections()])+"\n"
    (OUT/"comparison.md").write_text(text,encoding="utf-8")
    chart=""
    for v,label in versions.items():
        c,w,d=counts(known,v)
        chart+=f"<div class='bar'><b>{label}</b><div class='track'><i style='width:{c/412:.5%}'></i><i style='width:{w/412:.5%}'></i></div><span>{c} correct · {w} wrong · {d} deferred</span></div>"
    body=markdown.markdown(text,extensions=["tables"]).replace("<table>","<div class='scroll'><table>").replace("</table>","</table></div>")
    body=body.replace("<h2>Decisions",f"<aside><p>412 supported images  /  Green = correct · Orange = wrong · Gray = deferred</p>{chart}</aside><h2>Decisions")
    style="""body{max-width:1090px;margin:3em auto;padding:0 4vw;color:#183c34;font:16px/1.55 'Segoe UI',sans-serif}h1{font-size:2.3em;line-height:1.2}h2{margin:2em 0 .6em;border-top:2px solid #c7dbd1;padding-top:.6em}h3{margin-top:1.6em}p{max-width:88ch}aside{padding:12px 22px 20px;background:#f3f7f5;border-radius:10px}.bar{display:grid;grid-template-columns:55px 1fr 266px;align-items:center;margin:8px 0;gap:12px;font-size:14px}.track{height:16px;background:#dbe4e3;display:flex;border-radius:3px;overflow:hidden}i{background:#16805e}i+i{background:#db6b35}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font:14px/1.4 'Segoe UI',sans-serif;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:9px 7px}th:first-child,td:first-child{text-align:left}th{background:#154839;color:white}tr:nth-child(even){background:#edf4f0}a{color:#006e54}header{font-weight:bold;letter-spacing:.15em;color:#16805e;font-size:13px}@media(max-width:700px){.bar{grid-template-columns:46px 1fr}.bar span{grid-column:2}}@media print{body{margin:0;padding:0;font-size:11pt}table{font-size:8pt}th,td{padding:4px}aside,table{break-inside:avoid}h2,h3,h4{break-after:avoid}*{print-color-adjust:exact}}"""
    Path("../output/Leafy24-comparison.html").write_text("<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>Leafy V2.4 | Field replay</title><style>"+style+"</style><body><header>LEAFY &nbsp; / &nbsp; RESEARCH REPORT &nbsp; / &nbsp; 437 IMAGES</header>"+body+"</body></html>",encoding="utf-8")


if __name__=="__main__":
    summary()
    if (OUT/"findings.md").exists():
        publish()
