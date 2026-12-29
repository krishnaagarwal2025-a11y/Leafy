"""Fine-tune the released V2 pair on a field extension plus six-class replay."""
import hashlib
import json
import random
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import f1_score
from torch import nn
from torchvision import transforms as T

from leafy.v2.train import build_backbone
from leafy.v2.quality import fit_temperature


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_rows(rows, labels):
    seen = set()
    for r in rows:
        if (r['file'] in seen or Path(r['file']).name != r['file']
                or r['split'] not in ('train','validation') or r['label'] not in labels
                or r['source'] not in ('field','v2')):
            raise ValueError(r)
        seen.add(r['file'])
    return rows


class Leaves(torch.utils.data.Dataset):
    def __init__(self, root, rows, labels, size, training):
        self.root, self.rows, self.labels, self.size = root, rows, labels, size
        aug = [T.RandomHorizontalFlip(), T.RandomVerticalFlip(.25),
               T.RandomRotation(18, fill=(124,116,104)),
               T.ColorJitter(.2,.18,.12,.025)] if training else []
        self.transform = T.Compose(aug + [T.ToTensor(), T.Normalize(
            [.485,.456,.406],[.229,.224,.225])])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / row['file']) as img:
            image = ImageOps.pad(img.convert('RGB'),(self.size,self.size),
                                 color=(124,116,104),method=Image.Resampling.LANCZOS)
        return self.transform(image), self.labels.index(row['label'])


def tune(name, weights, root, out, data_hash, smoke=False, device="cuda", version="2.2"):
    random.seed(22)
    torch.manual_seed(22)
    np.random.seed(22)
    device = 'cpu' if smoke else device
    ck = torch.load(weights, map_location='cpu', weights_only=True)
    cfg = ck['config']
    labels = list(cfg['labels'])
    assert cfg['model'] == name and len(labels) == 6
    rows = checked_rows(json.loads((root/'rows.json').read_text()), labels)
    net, stage, head, _ = build_backbone(name,len(labels),pretrained=False)
    net.load_state_dict(ck['model'])
    del ck
    net.to(device)
    opt = torch.optim.AdamW([{'params':stage.parameters(),'lr':3e-5},
                             {'params':head.parameters(),'lr':1e-4}],weight_decay=.01)
    amp = device == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    train, val = [[r for r in rows if r['split']==split] for split in ('train','validation')]
    if smoke:
        train, val = train[:2], val[:2]
    def loader(group, training):
        return torch.utils.data.DataLoader(Leaves(root,group,labels,cfg['size'],training),
            batch_size=16,shuffle=training,num_workers=2 if amp else 0,pin_memory=amp)
    train_dl, val_dl = loader(train,True), loader(val,False)
    history = []
    best = -1
    for epoch in range(0, 2 if smoke else 6):
        if epoch:
            net.eval()
            stage.train()
            head.train()
            for m in net.modules():
                if isinstance(m,nn.BatchNorm2d):
                    m.eval()
            for step,(x,y) in enumerate(train_dl):
                if step % 25 == 0:
                    print(name,epoch,step,flush=True)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device, enabled=amp):
                    loss = nn.functional.cross_entropy(net(x.to(device)),y.to(device),label_smoothing=.03)
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite loss')
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
        net.eval()
        with torch.inference_mode():
            logits = torch.cat([net(x.to(device)).cpu() for x,_ in val_dl]).numpy()
        truth = np.array([labels.index(r['label']) for r in val])
        pred = logits.argmax(1)
        metrics = dict(epoch=epoch)
        for source in ('field','v2'):
            mask = np.array([r['source']==source for r in val])
            if mask.any():
                metrics[source] = float(f1_score(truth[mask],pred[mask],labels=np.unique(truth[mask]),
                                                 average='macro',zero_division=0))
        score = np.mean(list(metrics.values())[1:])
        history.append(metrics)
        print(name, metrics,flush=True)
        if smoke:
            continue
        (out/f'{name}.json').write_text(json.dumps(history,indent=2))
        if score > best:
            best = score
            config = dict(cfg, manifest_sha256=digest(root/'rows.json'), data_sha256=data_hash,
                          parent_sha256=digest(weights), run_version=version, seed=22)
            torch.save(dict(config=config,model=net.state_dict(),epoch=epoch,
                            temperature=float(fit_temperature(logits,truth))),out/f'{name}.pt')
            np.savez_compressed(out/f'{name}.npz',logits=logits,targets=truth,
                                ids=[r['file'] for r in val])
    return history
