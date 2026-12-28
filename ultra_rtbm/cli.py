"""Command line front end. All calls go through the public RTBMEngine methods."""
import argparse, json, os, sys
from pathlib import Path
from . import RTBMEngine, Config

def parser():
    p=argparse.ArgumentParser(prog="ultra-tbm",allow_abbrev=False)
    sub=p.add_subparsers(dest="cmd",required=True)
    def base(name,mode=None,backends=()):
        x=sub.add_parser(name,allow_abbrev=False)
        x.add_argument("--manifest",type=Path,help="Phase 3 asset manifest (or ULTRA_RTBM_MANIFEST)")
        x.add_argument("--out-dir","--output",type=Path,default=Path("runs"))
        if name in ("search","rfam"):
            x.add_argument("--workers",choices=[1,4],type=int,default=4)
        if name=="search":
            cache=x.add_mutually_exclusive_group()
            cache.add_argument("--no-cache",action="store_true",help="disable the accepted default mmap")
            cache.add_argument("--cache-dir",type=Path)
        if name in ("build-cache","inspect"):
            x.add_argument("--cache-dir",type=Path,required=name=="build-cache")
        if mode:x.add_argument("--mode",choices=[mode],default=mode)
        x.add_argument("--backend",choices=backends or ["cpu"],default=backends[0] if backends else "cpu")
        return x
    x=base("search","exact",["auto","cpu-exact","cpu-ref","cuda-exact"])
    x.add_argument("--contract",required=True,choices=["full_evidence","std_only"])
    x.add_argument("--key",action="append",dest="keys",help="frozen dev60 key, repeat for a batch, default all")
    x.add_argument("--no-reuse-q",action="store_true")
    x.add_argument("--pack",dest="pack_options",help="full_evidence only: off, all, or comma-separated uid,nominate,medoid,features,fill")
    x.add_argument("--lib-dir",type=Path,help="optional library directory for explicit cuda-exact")
    x=base("rfam","exact",["auto","infernal-cpu"])
    x.add_argument("--schedule",choices=["static","dynamic"])
    x.add_argument("--panel",choices=["dev60","dev240"],required=True)
    x=base("search3d","deterministic",["auto","cpu4","cuda"])
    x.add_argument("--panel",required=True,type=Path)
    x.add_argument("--lib-dir",type=Path)
    x.add_argument("--audit",action="store_true")
    base("build-cache")
    base("inspect").add_argument("--verify-cache",action="store_true")
    return p

def main(argv=None):
    args=parser().parse_args(argv)
    for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS","BLIS_NUM_THREADS"):
        os.environ[k]="1"
    config=Config(manifest=args.manifest,out_dir=args.out_dir,workers=getattr(args,"workers",4),
                  cache_dir=getattr(args,"cache_dir",None),reuse_q=not getattr(args,"no_reuse_q",False),
                  lib_dir=getattr(args,"lib_dir",None),pack_options=getattr(args,"pack_options",None))
    try:
        with RTBMEngine(config,use_default_cache=not getattr(args,"no_cache",False)) as engine:
            if args.cmd=="search":
                if args.contract=="full_evidence":
                    engine.search_full(args.keys,mode=args.mode,backend=args.backend)
                else:
                    engine.search_std(args.keys,mode=args.mode,backend=args.backend,export=True)
            elif args.cmd=="rfam":
                engine.rfam(args.panel,mode=args.mode,backend=args.backend,schedule=args.schedule)
            elif args.cmd=="search3d":
                engine.search3d(args.panel,mode=args.mode,backend=args.backend,audit=args.audit,export=True)
            elif args.cmd=="build-cache":
                engine.build_cache()
            else:
                engine.inspect(verify_cache=args.verify_cache)
            m=engine.last_manifest
            out=dict(manifest=str(config.out_dir/m['run_id']/'run_manifest.json'),
                     run_id=m['run_id'],contract=m['contract'],backend=m['resolved_backend'])
            if args.cmd in ('inspect','build-cache'):out['report']=m['outputs']
            print(json.dumps(out,sort_keys=True))
    except (AssertionError,KeyError,TypeError,RuntimeError,ImportError,OSError,ValueError) as ex:
        print(f"ultra-tbm: {type(ex).__name__}: {ex}",file=sys.stderr)
        return 1
    return 0

