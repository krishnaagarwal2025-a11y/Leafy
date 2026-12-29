"""Generate a self-contained Colab notebook using the same functions as the CPU smoke test."""
import ast
import csv
import hashlib
import json
from pathlib import Path


def functions(module, names):
    text = Path('leafy/v2',module+'.py').read_text()
    return '\n\n'.join(ast.get_source_segment(text,node) for node in ast.parse(text).body
                      if isinstance(node,ast.FunctionDef) and node.name in names)


def build(version="22"):
    path = Path(f'artifacts/v{version}/leafy{version}.zip')
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assets = json.loads(Path('experiments/v2/expanded/release_manifest.json').read_text())['assets']
    weights = {k:assets[k] for k in ['convnext_tiny','efficientnet_b3']}
    source = Path('leafy/v2/tune22.py').read_text()
    source = source.replace('from leafy.v2.train import build_backbone',functions('train',['build_backbone']))
    source = source.replace('from leafy.v2.quality import fit_temperature','import math\n'+functions(
        'quality',['softmax_np','nll_score','fit_temperature']))
    setup = f"""import torch, requests, shutil, json, hashlib, zipfile
from pathlib import Path
from google.colab import files
assert torch.cuda.is_available(), 'Select a free T4 runtime'
print(torch.cuda.get_device_name())
data_hash = '{sha}'
assets = {weights!r}
bundle = Path('leafy22.zip')
if not bundle.exists():
    files.upload()
assert hashlib.sha256(bundle.read_bytes()).hexdigest()==data_hash, 'Wrong or incomplete training archive'
root = Path('leafy22_inputs')
with zipfile.ZipFile(bundle) as archive:
    archive.extractall(root)
out = Path('leafy22_results')
out.mkdir(exist_ok=True)
for name,info in assets.items():
    path = Path(info['filename'])
    if not path.exists():
        res = requests.get(info['url'],timeout=180)
        res.raise_for_status()
        path.write_bytes(res.content)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==info['sha256']
print('Verified data and both parent checkpoints')
"""
    run = """for name,info in assets.items():
    tune(name,Path(info['filename']),root,out,data_hash)
    torch.cuda.empty_cache()
    shutil.copy(root/'rows.json',out/'rows.json')
    shutil.make_archive('Leafy22-results','zip',out)
    print('Saved',name,flush=True)
files.download('Leafy22-results.zip')
"""
    if version in ("24", "27"):
        setup = setup.replace('leafy22',f'leafy{version}')
        run = run.replace('Leafy22',f'Leafy{version}').replace('root,out,data_hash)',f"root,out,data_hash,version='2.{version[-1]}')")
    if version == "27":
        setup = setup.replace("if not bundle.exists():\n    files.upload()", f"""import time
print('Upload leafy27.zip via Files', flush=True)
for _ in range(300):
    if bundle.exists() and bundle.stat().st_size == {path.stat().st_size}:
        break
    time.sleep(3)
else:
    raise TimeoutError('Upload leafy27.zip and rerun')""")
        base = Path("experiments/v24/replay.csv")
        with base.open(newline="") as stream:
            common = sum(r["split"] == "validation" for r in csv.DictReader(stream))
        run = run.replace("files.download('Leafy27-results.zip')", f"""result = Path('Leafy27-results.zip')
print('Archive bytes', result.stat().st_size, 'SHA256', hashlib.sha256(result.read_bytes()).hexdigest())
validation = [r for r in json.loads((root/'rows.json').read_text()) if r['split']=='validation']
for name in assets:
    checkpoint = torch.load(out/f'{{name}}.pt', map_location='cpu', weights_only=True)
    labels = checkpoint['config']['labels']
    print('Selected', name, checkpoint['epoch'], digest(out/f'{{name}}.pt'))
    with np.load(out/f'{{name}}.npz') as data:
        y, pred = data['targets'], data['logits'].argmax(1)
    for group in ('v2','field','added'):
        mask = np.array([(i >= {common} if group=='added' else i < {common} and r['source']==group)
                         for i,r in enumerate(validation)])
        classes = np.unique(y[mask])
        print(name, group, f1_score(y[mask],pred[mask],labels=classes,average='macro'),
              [(labels[i],int(((y==i)&(pred==i)&mask).sum()),int(((y==i)&mask).sum())) for i in classes])""")
    cells = []
    for code in [setup,source,run]:
        compile(code,'notebook','exec')
        cells.append(dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=code.splitlines(True)))
    notebook = dict(cells=cells,nbformat=4,nbformat_minor=4,metadata=dict(
        accelerator='GPU',colab=dict(gpuType='T4'),kernelspec=dict(name='python3',display_name='Python 3')))
    Path(f'experiments/v{version}/Leafy{version}.ipynb').write_text(json.dumps(notebook,indent=1))


if __name__=='__main__':
    build()
