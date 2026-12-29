from common import *
import re,subprocess
cu=Path(os.environ['NVCC']).with_name('cuobjdump')
so='../libsearch3d_v2_tm1_fast_gpu.so'
out=subprocess.check_output([cu,'--dump-resource-usage',so],text=True)
Path('resource_fast.log').write_text(out)
raw=Path('ptxas_fast.log').read_text()
rows=[]
for name,regs,stack,shared,local in re.findall(r'Function (\S+):\s+REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)',out):
    p=re.search('Function properties for '+re.escape(name)+r'\s+(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads\s+ptxas info\s+: Used (\d+) registers',raw)
    require(p and p[1]==stack and p[4]==regs,name)
    r=dict(name=name,regs=int(regs),local_bytes=int(local),static_shared=int(shared),dynamic_shared=0,stack=int(stack),spill_stores=int(p[2]),spill_loads=int(p[3]))
    require(not any(list(r.values())[2:]),r)
    rows.append(r)
require(len(rows)==23==raw.count('Function properties for'),'kernel count')
export('../ptxas_tm1_fast_report.json',dict(target='sm_89',source_of_dynamic_shared='all launches use default third parameter of 0',nvcc=raw.splitlines()[3],library_sha256=sha(so),build=Path('gpu_build.sh').read_text(),cuobjdump=sha('resource_fast.log'),ptxas=sha('ptxas_fast.log'),kernels=rows,n=len(rows),all_zero_stack_local_shared_spills=True))
