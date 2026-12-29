"""Install once in each Python worker before binding the frozen features."""
from collections import Counter
from pathlib import Path
import os,sys
calls=Counter({k:0 for k in ('legacy_read','direct_geom','contours','backfill','shortlist')})
class LegacyUse(PermissionError):pass
def block(name):
    def forbidden(*args,**kwargs):
        calls[name]+=1
        raise LegacyUse(name)
    return forbidden
def audit(event,args):
    if event not in ('open','ctypes.dlopen')or not isinstance(args[0],(str,bytes)):return
    p=os.path.realpath(os.fsdecode(args[0])).lower()
    if event=='open' and p==os.path.realpath(os.environ['DIAG']).lower() and not (args[2] & (os.O_WRONLY|os.O_RDWR|os.O_TRUNC|os.O_CREAT|os.O_APPEND)):return
    if any(x in p for x in ('/track_t2_','protenix3d_fold_search_top20','/t2/','/t2_','/retrieval.sha256')):
        block('legacy_read')()
    if any(x in p for x in ('_gt_sealed','test_post2021','/evaluation/','/evaluated/','lockbox','sealed71','e=2026','2025h2','/oracle_4layer','/posthoc','/scores/','/zeroshot','/group_sync_20261218/','/codex2_gpu1_audit_and_h800/'))or p.endswith('.parquet'):
        raise PermissionError('sealed path')
    if event=='open' and args[2] & (os.O_WRONLY|os.O_RDWR|os.O_TRUNC|os.O_CREAT|os.O_APPEND):
        if not (p.startswith(str(Path(__file__).resolve().parent.parent).lower()+'/')or p in ('/dev/null','/dev/tty','/dev/zero') or p.startswith('/dev/nvidia')):
            raise PermissionError('outside work root')
def bind(a):
    for name in list(calls):
        if name!='legacy_read':setattr(a,name,block(name))
sys.addaudithook(audit)
