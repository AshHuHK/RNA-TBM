"""One source of sequence-only pairing scores for pilot and final router, without any learned 2D weights."""
from common import *
guard()
import numpy as np
sys.path.append(os.environ['PROTENIX_ROOT_DIR']+'/anaconda3/envs/vienna/lib/python3.12/site-packages')
import RNA
phase=sys.argv[1]
assert active()and phase in ('pilot','val')
if phase=='val':verify('LOCKED_T4.sha256')
out=Path('ss_'+phase);out.mkdir(exist_ok=True)
for q in load('input/'+phase+'.json'):
 fc=RNA.fold_compound(q['seq']);_,e=fc.mfe();fc.exp_params_rescale(e);fc.pf()
 u=np.array(fc.bpp(),float)[1:,1:]
 i,j=np.where(np.triu(u,4)>=.50)
 assert np.isfinite(u).all()
 np.savez(out/(q['id']+'.npz'),i=i,j=j,p=u[i,j].astype('f4'))
 log(q['id'],len(i),RNA.__version__)
lock('SS_'+phase+'.sha256',['ss_mask.py',*out.glob('*.npz')])
