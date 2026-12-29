"""Restore the exact V2.2 image selection from public sources, verifying every file."""
import io, struct, zipfile, zlib, hashlib
from concurrent.futures import ThreadPoolExecutor
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from leafy.v2.data import acquire
from leafy.v2.field22 import BASE, ROOT, OUT, REV, records, pack


CITH = ('https://data.mendeley.com/public-files/datasets/gm6mfz8fz6/files/'
        '76c37961-a3c9-4c4e-b446-631bea237746/file_downloaded')


def restore_cith(rows, root=ROOT):
    if not rows:
        return
    def read(start, n):
        with requests.get(CITH,headers={'Range':f'bytes={start}-{start+n-1}'},
                          stream=True,timeout=90) as response:
            if response.status_code != 206:
                raise ValueError('CITH archive requires range support')
            return response.content
    offset = 10555980495
    archive = zipfile.ZipFile(io.BytesIO(read(offset,2000000)))
    def fetch_one(r):
        info = archive.getinfo(r['row'])
        raw = read(offset+info.header_offset,info.compress_size+1024)
        if raw[:4] != b'PK\x03\x04':
            raise ValueError('Invalid archive entry')
        pos = 30 + sum(struct.unpack_from('<HH',raw,26))
        b = raw[pos:pos+info.compress_size]
        if info.compress_type == 8:
            b = zlib.decompress(b,-15)
        if hashlib.sha256(b).hexdigest()!=r['sha256']:
            raise ValueError('CITH image changed')
        (root/(r['image_id']+'.jpg')).write_bytes(b)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch_one,rows))


def restore():
    ROOT.mkdir(parents=True,exist_ok=True)
    frozen = records(OUT/'replay.csv')
    base = {r['blob_sha']:r for r in records(BASE)}
    need = [base[r['file'][:-4]] for r in frozen if r['source']=='v2']
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(acquire,need))
    restore_field(records(OUT/'field.csv'), ROOT)
    pack(frozen)


def restore_field(rows, root):
    root.mkdir(parents=True,exist_ok=True)
    pages = {}
    cith = []
    for r in rows:
        if (root/(r['image_id']+'.jpg')).exists():
            continue
        if r['revision']=='gm6mfz8fz6/1':
            cith.append(r)
            continue
        pages.setdefault(int(r['row'])//100, []).append(r)

    def fetch(page):
        with requests.Session() as s:
            s.mount('https://',HTTPAdapter(max_retries=Retry(total=4,backoff_factor=2,
                status_forcelist=[429,500,502,503,504])))
            response = s.get('https://datasets-server.huggingface.co/rows',params=dict(
                dataset='timm/plant-pathology-2021',config='default',split='train',
                offset=100*page,length=100),timeout=60)
            response.raise_for_status()
            entries = {x['row_idx']:x['row'] for x in response.json()['rows']}
            for r in pages[page]:
                entry = entries[int(r['row'])]
                url = entry['image']['src']
                if (REV not in url or entry['image_id']!=r['image_id'] or
                        entry['label_names']!=[r['label']]):
                    raise ValueError('Dataset revision or metadata changed')
                path = root/(r['image_id']+'.jpg')
                if not path.exists():
                    response = s.get(url,timeout=60)
                    response.raise_for_status()
                    path.write_bytes(response.content)

    with ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch,pages))
    restore_cith(cith,root)

    for r in rows:
        file = root/(r['image_id']+'.jpg')
        if hashlib.sha256(file.read_bytes()).hexdigest()!=r['sha256']:
            raise ValueError(f'Field checksum mismatch: {file}')



if __name__=='__main__':
    restore()
