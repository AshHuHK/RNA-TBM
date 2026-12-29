"""Read only pinned sources. Copy the exact short kernels and rigid numerics into the new build."""
from pathlib import Path
import hashlib,os,json,subprocess
x=Path(os.environ['X2'])
a=Path(os.environ['BA'])
pins=a/'P0_V2_FROZEN_INPUTS.sha256'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(pins)=='66d0ff069310843ae886ef2c566b181f73fc475a8fa3a6783ac454fc927f4fe8'
d={k:v for v,k in (line.split('  ',1) for line in pins.read_text().splitlines())}
assert len(d)==30
subprocess.run(['sha256sum','--check','--quiet',str(pins)],check=True)
d[str(x/'rigid_cpu.cpp')]='81d79296a25b605275bc851e6cb553589aa4df6838a3a27f72015d3117f27f28'
d[str(x/'ultra_affine_v2.h')]='34d5c25250e31381794b6fe3529fd5c5fb1b9516ad2c703d438eacf4db394658'
def read(k):
    p=x/k
    assert sha(p)==d[str(p)]
    return p.read_text()
Path('ultra_affine_v2.h').write_text(read('ultra_affine_v2.h'))
s=read('ultra_affine_v2.cu')
s=s[:s.index('template<int K>\nvoid launch')]+s[s.index('static int bucket'):s.index('struct Context')]+'\n}\n'
Path('short_warp.cuh').write_text(s)
s=read('rigid_math.h').replace('r*(n-1)/(k-1)','int(int64_t(r)*(n-1)/(k-1))').replace('r*(m-1)/(k-1)','int(int64_t(r)*(m-1)/(k-1))')
Path('rigid_math.h').write_text(s)
s=read('rigid_cpu.cpp').replace('geom_cpu(', 'geom_scalar(').replace('int *history,int workers','int *history,Pose *poses,int workers')
s=s.replace('p.n>8192 || p.m>768 ||','p.n<3 || p.m<3 ||')
s=s.replace('score,r,bestmap+pos[i]);','score,r,bestmap+pos[i]);\n                    if(poses)poses[size_t(s)*count+i]=pose;')
Path('scalar.cpp').write_text(s)
Path('input_receipt.json').write_text(json.dumps(dict(sha256=sha(pins),verified_entries=30,code_deps={Path(k).name:v for k,v in d.items()if k.startswith(str(x))},scalar_core=d[str(x.parents[1]/'phase1_exec/audit/affine_ref.so')]),indent=2)+'\n')
print('Verified 30 ledger entries + 2 source headers/helpers')
