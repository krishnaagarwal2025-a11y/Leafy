"""Build a screened field extension and compact six-class replay for Colab."""
import hashlib, io, json, random, zipfile
from collections import Counter
from pathlib import Path
from PIL import Image, ImageOps
from leafy import LABELS
from leafy.cornell import fingerprint, records, write
from leafy.download import blob_hash

ROOT = Path('artifacts/v22')
OUT = Path('experiments/v22')
BASE = Path('experiments/v2/expanded/manifest_6class.csv')
REV = 'ce9371685ebc24cf250bd02a8e0f6274b0c775d3'


def screen():
    refs = [r for p in [Path('results/data/processed/manifest.csv'),
            *Path('experiments/v2').rglob('manifest*.csv')] for r in records(p)]
    pixels = {r['pixel_sha'] for r in refs}
    hashes = {int(r['dhash'], 16) for r in refs}
    hashes.update(json.loads(Path('experiments/v2/cornell-dhash.json').read_text()))
    blocked = {r['sha256'] for r in records(Path('results/cornell/audit.csv'))}
    prior = records(Path('../output/Leafy-170.csv'))
    if len(prior) != 170:
        raise ValueError('Missing regression cohort')
    for r in prior:
        path = next(Path('artifacts') / folder / r['file'] for folder in
                    ('live-check','field30','compare21') if (Path('artifacts') / folder / r['file']).is_file())
        b = path.read_bytes()
        if hashlib.sha256(b).hexdigest() != r['sha256']:
            raise ValueError(path)
        px, variants = fingerprint(b)
        pixels.add(px)
        hashes.update(variants)
        blocked.add(r['sha256'])
    result, rejected = [], Counter()
    counts = Counter()
    jobs = json.loads((ROOT/'jobs').read_text())
    for key, source in json.loads((ROOT/'cith.json').read_text()).items():
        jobs.append(dict(row=dict(image_id=key),source=source))
    cache = ROOT/'fingerprints.json'
    saved = json.loads(cache.read_text()) if cache.exists() else {}
    for item in jobs:
        x = item['row']
        if 'source' in item:
            label = 'powdery_mildew'
            revision = 'gm6mfz8fz6/1'
            source = item['source']
        else:
            label = {(2,):'healthy', (3,):'powdery_mildew'}[tuple(x['labels'])]
            if REV not in x['image']['src'] or x['label_names'] != [label]:
                raise ValueError(x['image_id'])
            revision, source = REV, item['row_idx']
        path = ROOT / (x['image_id']+'.jpg')
        if not path.exists():
            rejected['unavailable'] += 1
            continue
        b = path.read_bytes()
        sha = hashlib.sha256(b).hexdigest()
        if sha not in saved:
            saved[sha] = fingerprint(b)
        px, variants = saved[sha]
        gap = min((a ^ h).bit_count() for a in variants for h in hashes)
        if px in pixels or sha in blocked or gap <= 6:
            rejected['duplicate_or_near'] += 1
            continue
        pixels.add(px)
        hashes.add(variants[0])
        split = 'validation' if counts[label] % 5 == 0 else 'train'
        if 'source' in item:
            split = 'validation' if 'IMG20230502' in source else 'train'
        counts[label] += 1
        result.append(dict(image_id=x['image_id'], row=source, revision=revision,
                           label=label, split=split, sha256=sha, min_distance=gap))
    cache.write_text(json.dumps(saved))
    print(counts,rejected,flush=True)
    if min(counts[l] for l in ('healthy','powdery_mildew')) < 75:
        raise ValueError('Incomplete field cohort')
    write(OUT/'field.csv',result)


def pack(frozen=None):
    base = records(BASE)
    rows = []
    if frozen:
        mapping = {r['blob_sha']:r for r in base}
        for entry in frozen:
            if entry['source']=='v2':
                r = mapping[entry['file'][:-4]]
                if r['split_v2'] not in ('train','validation'):
                    raise ValueError('Test exposure')
                rows.append((Path('data/v2/raw')/r['path'],r['blob_sha'],r['label'],r['split_v2'],'v2'))
    for label in ([] if frozen else LABELS):
        train = [r for r in base if r['label']==label and r['split_v2']=='train'
                 and (Path('data/v2/raw')/r['path']).is_file()]
        for r in random.Random(22).sample(train, 190) + [
                r for r in base if r['label']==label and r['split_v2']=='validation']:
            rows.append((Path('data/v2/raw')/r['path'],r['blob_sha'],label,r['split_v2'],'v2'))
    for r in records(OUT/'field.csv'):
        rows.append((ROOT/(r['image_id']+'.jpg'),r['sha256'],r['label'],r['split'],'field'))
    manifest = []
    with zipfile.ZipFile(ROOT/'leafy22.zip','w') as z:
        for path, expected, label, split, source in rows:
            b = path.read_bytes()
            if (blob_hash(b) if source=='v2' else hashlib.sha256(b).hexdigest()) != expected:
                raise ValueError(path)
            with Image.open(io.BytesIO(b)) as im:
                im = ImageOps.exif_transpose(im).convert('RGB')
                im.thumbnail((384,384),Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                im.save(buf,'JPEG',quality=94)
            key = expected+'.jpg'
            z.writestr(zipfile.ZipInfo(key),buf.getvalue())
            manifest.append(dict(file=key,label=label,split=split,source=source))
        z.writestr(zipfile.ZipInfo('rows.json'),json.dumps(manifest))
    if frozen and frozen != manifest:
        raise ValueError('Replay changed')
    if not frozen:
        write(OUT/'replay.csv',manifest)
    print(Counter((r['source'],r['split']) for r in manifest))


if __name__ == '__main__':
    screen()
    pack()
