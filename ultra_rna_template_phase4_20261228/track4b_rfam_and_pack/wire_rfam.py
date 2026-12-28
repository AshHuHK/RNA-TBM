"""Apply the minimal Rfam hooks to a private copy of Phase 3."""
from windows import W,src
pkg=W/'pkg/ultra_rtbm'
def wiring(name,edits):
    s=(src/'ultra_rtbm'/name).read_text()
    for old,new in edits:
        assert s.count(old)==1,old
        s=s.replace(old,new)
    (pkg/name).write_text(s)
wiring("rfam.py",[
("from . import _infernal as impl","from . import _infernal as impl, rfam_dynamic_adapter as scheduler"),
("def execute(assets,panel,workers,out,tracer):",'''def execute(assets,panel,workers,out,tracer,schedule=None):
    if schedule is None:schedule=scheduler.DEFAULT_SCHEDULE
    if schedule not in ("static","dynamic"):raise ValueError("invalid Rfam schedule")'''),
("rows,stats=impl.scan(assets,out,fa,seqs,workers,0)","rows,stats=scheduler.scan(assets,out,fa,seqs,workers,0,schedule)"),
("return dict(hashes=hashes,",'''return dict(schedule=schedule,batches=len(stats["log"]),hashes=hashes,''')])
wiring("api.py",[
('backend="auto")->RfamEvidenceV1:', 'backend="auto",schedule:Literal["static","dynamic"]|None=None)->RfamEvidenceV1:'),
('stats=rfam.execute(assets,panel,self.config.workers,run.out,run.trace)',
 'stats=rfam.execute(assets,panel,self.config.workers,run.out,run.trace,schedule)'),
("panel=panel,stats=stats,workers=",'''panel=panel,stats=stats,schedule=stats["schedule"],workers=''')])
wiring("cli.py",[
('    x=base("rfam","exact",["auto","infernal-cpu"])','''    x=base("rfam","exact",["auto","infernal-cpu"])
    x.add_argument("--schedule",choices=["static","dynamic"])'''),
("engine.rfam(args.panel,mode=args.mode,backend=args.backend)","engine.rfam(args.panel,mode=args.mode,backend=args.backend,schedule=args.schedule)")])

