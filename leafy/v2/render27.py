"""Render the field comparison with a common denominator for all decision bars."""
import json
from pathlib import Path

import markdown

from leafy.v2.download27 import OUT


def render():
    metrics = json.loads((OUT / "metrics.json").read_text())["supported"]
    chart = ["<aside><strong>412 supported uploads per version</strong><p>Green = correct &nbsp; Orange = wrong &nbsp; Grey = deferred</p>"]
    for key in ("v2","v21","v22","v23","v24","v25","v26","v27"):
        m = metrics[key]
        c,w,d = (m[k] for k in ("correct","wrong","deferred"))
        chart.append(f"""<div class="row"><b>V2.{key[2:] or '0'}</b>
          <div class="track"><i style="width:{c/412:.6%}"></i><i style="width:{w/412:.6%}"></i></div>
          <span>{c} correct &middot; {w} wrong &middot; {d} deferred</span></div>""")
    chart.append("</aside>")
    body = markdown.markdown((OUT / "comparison.md").read_text(encoding="utf-8"),extensions=["tables"])
    body = body.replace("<h2>Supported cases", "".join(chart)+"<h2>Supported cases")
    body = body.replace("<table>",'<div class="scroll"><table>').replace("</table>","</table></div>")
    style = """body{max-width:1050px;margin:3em auto;padding:0 4vw;font:16px/1.55 Segoe UI,sans-serif;color:#193e34}
    aside{background:#edf5f1;padding:1.3em;border-radius:12px}aside p{margin:0 0 1em}
    .row{display:grid;grid-template-columns:55px 1fr 270px;gap:10px;align-items:center;margin:.4em 0;font-size:14px}
    .track{display:flex;height:16px;background:#cfdbdb}i{background:#13805c}i+i{background:#d96528}
    h2{margin-top:1.6em;border-top:2px solid #cfdbdb;padding-top:.6em}
    table{border-collapse:collapse;font-size:14px;width:100%;white-space:nowrap}
    th,td{padding:8px}th{background:#134738;color:white}tr:nth-child(even){background:#eef5f2}
    .scroll{overflow:auto}a{color:#086747}p{max-width:90ch}
    @media(max-width:650px){.row{grid-template-columns:45px 1fr}span{grid-column:2}}
    @media print{*{print-color-adjust:exact}table,aside{break-inside:avoid}h2,h3{break-after:avoid}td,th{padding:3px}}"""
    html = '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Leafy V2.7 field comparison</title>'
    (OUT / "comparison.html").write_text(html+"<style>"+style+"</style><body>"+body+"</body></html>",encoding="utf-8")


if __name__ == "__main__":
    render()
