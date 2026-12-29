"""Reproduce the field run locally with full precision, preserving the existing candidates."""
import zipfile
import torch

from leafy.v2.field22 import ROOT, OUT
from leafy.v2.tune22 import tune, digest
from leafy.v2.release import resolve_asset


def main():
    torch.set_num_threads(4)
    bundle = ROOT/'leafy22.zip'
    root = ROOT/'inputs'
    out = ROOT/'cpu'
    if digest(bundle) not in (OUT/'Leafy22.ipynb').read_text():
        raise ValueError('Rebuild the notebook for the verified data archive first')
    out.mkdir(exist_ok=True)
    with zipfile.ZipFile(bundle) as archive:
        archive.extractall(root)
    for name in ('convnext_tiny','efficientnet_b3'):
        if (out/f'{name}.pt').exists():
            raise FileExistsError(f'Preserve or move the existing {name} checkpoint before retraining')
        tune(name,resolve_asset(name),root,out,digest(bundle),device='cpu')


if __name__=='__main__':
    main()
