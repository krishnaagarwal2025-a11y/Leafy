"""Check candidate weights against the saved validation logits and frozen replay."""
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from leafy import LABELS
from leafy.v2.field22 import OUT, ROOT, records
from leafy.v2.release import load_release_manifest
from leafy.v2.tune22 import Leaves, build_backbone, digest


def verify(folder, inputs, out=OUT, bundle=ROOT/'leafy22.zip', version='2.2'):
    rows = json.loads((inputs/'rows.json').read_text())
    if rows != records(out/'replay.csv'):
        raise ValueError('Wrong input cohort')
    val = [r for r in rows if r['split']=='validation']
    assets = load_release_manifest()['assets']
    report = {}
    torch.set_num_threads(3)
    for name in ('convnext_tiny','efficientnet_b3'):
        path = folder/f'{name}.pt'
        ck = torch.load(path, map_location='cpu', weights_only=True)
        cfg = ck['config']
        history = json.loads((folder/f'{name}.json').read_text())
        best = max(history, key=lambda r:r['field']+r['v2'])
        assert ck['epoch']==best['epoch'] and ck['epoch']>0 and len(history)==6
        assert cfg['model']==name and tuple(cfg['labels'])==tuple(LABELS)
        assert cfg['parent_sha256']==assets[name]['sha256']
        assert cfg['data_sha256']==digest(bundle) and cfg['run_version']==version
        assert cfg['manifest_sha256']==digest(inputs/'rows.json')
        assert 0 < ck['temperature'] < 100
        net = build_backbone(name,len(LABELS),pretrained=False)[0]
        net.load_state_dict(ck['model'],strict=True)
        net.eval()
        dataset = Leaves(inputs,val,list(LABELS),cfg['size'],False)
        with np.load(folder/f'{name}.npz',allow_pickle=False) as data:
            logits, truth = data['logits'], data['targets']
            assert np.isfinite(logits).all() and data['ids'].tolist()==[r['file'] for r in val]
            assert truth.tolist()==[LABELS.index(r['label']) for r in val]
        with torch.inference_mode():
            indexes = [0,len(val)-1,812]
            observed = net(torch.stack([dataset[i][0] for i in indexes])).numpy()
            np.testing.assert_allclose(observed,logits[indexes],atol=.001,rtol=.001)
        pred = logits.argmax(1)
        metrics = dict(sha256=digest(path),epoch=ck['epoch'],temperature=ck['temperature'],history=history)
        for source in ('field','v2'):
            mask = np.array([r['source']==source for r in val])
            score = f1_score(truth[mask],pred[mask],labels=np.unique(truth[mask]),average='macro',zero_division=0)
            assert abs(score-best[source])<1e-7
            metrics[source] = {LABELS[i]:dict(correct=int(((pred==i)&(truth==i)&mask).sum()),
                total=int(((truth==i)&mask).sum())) for i in np.unique(truth[mask])}
        report[name] = metrics
        print(name,best,metrics['field'])
    return report


if __name__=='__main__':
    folder = ROOT/'cpu'
    report = verify(folder,ROOT/'inputs')
    (OUT/'cpu_results.json').write_text(json.dumps(report,indent=2)+'\n')
    with zipfile.ZipFile(ROOT/'Leafy22-local.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for name in report:
            for suffix in ('pt','json','npz'):
                file = folder/f'{name}.{suffix}'
                z.write(file,file.name)
        z.write(OUT/'cpu_results.json','cpu_results.json')
        z.write(ROOT/'inputs'/'rows.json','rows.json')
