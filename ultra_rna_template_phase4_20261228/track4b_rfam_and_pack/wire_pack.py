"""Wire search flags without changing any cache source identity."""
from windows import W,src
from wire_rfam import wiring
d=W/'pkg/ultra_rtbm'
def patch(name,changes):
    path=d/name
    raw=path.read_text()
    for old,new in changes:
        assert raw.count(old)==1,old
        raw=raw.replace(old,new)
    path.write_text(raw)
wiring('assets.py',[('    lib_dir: Path | str | None = None','    lib_dir: Path | str | None = None\n    pack_options: str | None = None')])
wiring('search.py',[
('        self.setup.update(init_s=t1-t,ready_s=now()-t)','''        from .pack_opt_adapter import parse, PackAdapter
        self.parts=parse(config.pack_options) if self.fast else ()
        self.packer=PackAdapter(self.e) if self.parts else None
        self.setup.update(init_s=t1-t,ready_s=now()-t)'''),
('                stats=reference.full(e,a,task.output,self.config.reuse_q)','''                if self.packer is not None:
                    stats=self.packer.full(a,task.output,self.config.reuse_q,self.parts)
                else:
                    stats=reference.full(e,a,task.output,self.config.reuse_q)''')])
patch('api.py',[
('        cls=FullEvidenceV1 if kind=="full_evidence" else StandardV1','''        from .pack_opt_adapter import parse
        if self.config.pack_options is not None and parse(self.config.pack_options) and (kind!="full_evidence" or backend=="cpu-ref"):
            raise ValueError("pack optimization requires full_evidence and an optimized backend")
        cls=FullEvidenceV1 if kind=="full_evidence" else StandardV1'''),
('query_keys=[r[','pack_options=list(session.parts) if cls is FullEvidenceV1 else [],\\n                query_keys=[r['.replace('\\n','\n'))])
patch('cli.py',[
('    x.add_argument("--no-reuse-q",action="store_true")','''    x.add_argument("--no-reuse-q",action="store_true")
    x.add_argument("--pack",dest="pack_options",help="full_evidence only: off, all, or comma-separated uid,nominate,medoid,features,fill")'''),
('                  lib_dir=getattr(args,"lib_dir",None))','                  lib_dir=getattr(args,"lib_dir",None),pack_options=getattr(args,"pack_options",None))')])

