"""Extract the frozen warp recurrence and traceback, inserting uniform activity guards."""
from pathlib import Path
import hashlib
from locked import verify
verify()
root=Path('../../phase2_exec')
s=(root/'track2a_cuda_v2/ultra_affine_v2.cu').read_text()
assert hashlib.sha256(s.encode()).hexdigest()=='d1935f588847c004ca119d2dbfac9dacd7e6f0f12df95b32a3e554bce32494ed'
s=s[s.index("constexpr int W ="):s.index("using Clock =")]
def change(src,x,y):
    assert src.count(x)==1,x
    return src.replace(x,y)
s=change(s,'unsigned char *__restrict__ history) {','unsigned char *__restrict__ history, const unsigned char* stopped) {')
s=change(s,'int *__restrict__ maps) {','int *__restrict__ maps, const unsigned char* stopped) {')
s=change(s,'Task task = jobs[job];','Task task = jobs[job]; if (stopped[task.out]) return;')
s=change(s,'Task t=jobs[job];','Task t=jobs[job]; if (stopped[t.out]) return;')
Path('warp4.cuh').write_text('// Phase 2 v2. Only two additional activity guards.\n'+s)
# Instrument the original CPU reference at each affine call and early exit.
s=(root/'track2b_e2e_and_rfam/pair_c2f_exact.cpp').read_text()
assert hashlib.sha256(s.encode()).hexdigest()=='c9f02132c62cbc591b57a801db4557ed4e1fbe5e0e55bd7f58e1537920f84336'
s=s[:s.index('extern "C" void exact_path')]
s=change(s,'auto align=[&](const float *x){q.affine(','''int wave=0;
    compare_corr(cor,cells);
    auto align=[&](const float *x){float score=q.affine(''')
s=change(s,'8.f,.4f,m);};','8.f,.4f,m); compare_step(wave++,x,cells,score,m,n);};')
for index,code in [(1,1),(2,2),(4,3),(5,4)]:
    s=change(s,f'++stats[{index}];return;',f'++stats[{index}];stop({code});return;')
s=change(s,'if(rep)return;','if(rep){stop(5);return;}')
Path('oracle4.hpp').write_text('// Phase 2 C++ CPU oracle with audit hooks.\n'+s)
