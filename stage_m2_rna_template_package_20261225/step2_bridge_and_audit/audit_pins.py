"""Verify released package and the approved external source inventories."""
from pathlib import Path
import hashlib,json,os,time
PINS={'SHA256SUMS':'2607c74b8b4b662ddfa44f08d87f34cd10fb7ac85f294f1a9a3b9abb53a2343e',
      'meta/SOURCE_INPUTS.sha256':'2eed0ea827c4ecbc9479ea6f6bda7aecf7d0d2e29e595573f099f2644f545e7a',
      'meta/RNP_INPUTS.sha256':'ffe0556dc3fd500733c4203f7dcf4b3833b41a6686bed0644bfe4c0d0b58c5ad'}
def verify(path,expected):
    h=hashlib.sha256()
    with path.open('rb')as f:
        for piece in iter(lambda:f.read(2**21),b''):
            h.update(piece)
    if h.hexdigest()!=expected:
        raise ValueError('digest mismatch '+str(path))
def run(root,out,sums):
    t=time.monotonic()
    counts={}
    pins=dict(PINS,SHA256SUMS=sums)
    for key,pin in pins.items():
        inv=root/key
        raw=inv.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=pin:
            raise ValueError('inventory mismatch '+key)
        paths=set()
        for line in raw.decode().splitlines():
            expected,name=line.split('  ')
            path=Path(name)
            if key=='SHA256SUMS':
                if path.is_absolute() or '..' in path.parts or not (root/path).resolve().is_relative_to(root):
                    raise ValueError('external member '+name)
                path=root/path
            if path in paths or path.suffix=='.parquet' or ('SEALED' in name.upper() and path.name!='SEALED_BLIND_INPUTS_71.json'):
                raise ValueError('out of scope/duplicate '+name)
            verify(path,expected)
            paths.add(path)
        counts[key]=len(paths)
        print(key,len(paths),time.monotonic()-t,flush=True)
    (out/'pins.json').write_text(json.dumps(dict(passed=True,pins=pins,counts=counts,elapsed_s=time.monotonic()-t),indent=2)+'\n')
if __name__=='__main__':
    run(Path(os.environ['STEP1']).resolve(),Path('checks'),os.getenv('STEP1_SUMS_SHA',PINS['SHA256SUMS']))

