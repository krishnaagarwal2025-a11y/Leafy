from pathlib import Path
import requests,random,json,time
from concurrent.futures import ThreadPoolExecutor
from leafy.v2.field22 import REV
d=Path("artifacts/v24")
out=Path("experiments/v24")
def page(i,refresh=False):
    p=d/f"page{i}"
    for attempt in range(3):
        try:
            if not refresh and p.exists():return json.loads(p.read_bytes())["rows"]
            r=requests.get(f"https://datasets-server.huggingface.co/rows?dataset=timm%2Fplant-pathology-2021&config=default&split=train&offset={i*100}&length=100",timeout=35)
            r.raise_for_status()
            rows=r.json()["rows"]
            p.write_bytes(r.content)
            return rows
        except requests.RequestException as e:
            if attempt==0:print(i,type(e).__name__,getattr(e.response,"status_code",None),flush=True)
            time.sleep(3)
    return []
def fetch(item):
    r=lookup[item["row"]]
    url=r["image"]["src"]
    assert REV in url and r["image_id"]==item["image_id"] and r["label_names"]==[item["label"]]
    p=d/(item["image_id"]+".jpg")
    if p.exists():return True
    try:
        response=requests.get(url,timeout=45)
        response.raise_for_status()
        if response.content.startswith(b"\xff\xd8"):
            p.write_bytes(response.content)
            return True
    except requests.RequestException:pass
    return False
def main():
    d.mkdir(parents=True,exist_ok=True)
    out.mkdir(parents=True,exist_ok=True)
    global lookup
    with ThreadPoolExecutor(5) as pool:
        lookup={x["row_idx"]:x["row"] for batch in pool.map(page,range(65,125)) for x in batch}
        jobs=[]
        for label in ("healthy","rust","scab"):
            batch=[dict(row=i,image_id=r["image_id"],label=label,revision=REV) for i,r in lookup.items() if r["label_names"]==[label]]
            print(label,len(batch),flush=True)
            random.Random(24).shuffle(batch)
            jobs+=batch[:210]
        random.Random(24).shuffle(jobs)
        if not jobs:raise ValueError("No candidates")
        (out/"candidates.json").write_text(json.dumps(jobs,indent=1))
        print("downloaded",sum(pool.map(fetch,jobs)),flush=True)
if __name__=="__main__":main()
