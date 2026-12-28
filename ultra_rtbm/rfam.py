"""Run the unmodified Infernal executables. No prefiltering or query-result caches."""
from . import _infernal as impl, rfam_dynamic_adapter as scheduler
from .assets import digest, load, save

def execute(assets,panel,workers,out,tracer,schedule=None):
    if schedule is None:schedule=scheduler.default_schedule(workers)
    if schedule not in ("static","dynamic"):raise ValueError("invalid Rfam schedule")
    with tracer.span("verify"):
        assets.rfam(panel)
        fa,seqs=impl.panel(assets,panel)
    with tracer.span("scan"):
        rows,stats=scheduler.scan(assets,out,fa,seqs,workers,0,schedule)
    with tracer.span("align"):
        raw,fetch,ali=impl.align(assets,out,seqs,rows,workers,0)
        raw.update(hit17=rows,order=list(seqs))
    with tracer.span("project"):
        mapping,errors=impl.check_projection(assets,seqs,raw)
        expected=assets.m2["rfam_panels"][panel]
        if errors or len(rows)!=expected["n_hits"] or len(raw["accessions"])!=expected["n_accessions"]:
            raise ValueError("Rfam projection mismatch")
        cols=['accession','slice_sto_id','projected_sto_id','uid','lo','hi']
        save(out/'projection.json',dict(columns=cols,ids=mapping,errors=errors))
        by_key={s[1:]:[] for s in seqs}
        for hits in raw['records'].values():
            for h in hits:
                uid=h['row']
                matches=[x for x in mapping if x[:2]==[h['accession'],h['sto_id']]]
                if len(matches)!=1:raise ValueError("ambiguous projected identifier")
                by_key[str(uid)].append(dict(h,sto_id=matches[0][2]))
        target=load(assets.PROJ/'dev2171_rfam_pp.json')['hits']
        # Use the source dataset's family order, keeping stable occurrences of duplicate records.
        for uid,hits in by_key.items():
            src=target[uid]
            idx=[src.index(h) for h in hits]
            ordered=[h for _,h in sorted(zip(idx,hits),key=lambda kv:kv[0])]
            if ordered!=src:raise ValueError("projected hit list mismatch")
            by_key[uid]=ordered
        save(out/'dev2171_projection.json',by_key)
    with tracer.span("write"):
        (out/'hit17.tsv').write_bytes(''.join('\t'.join(r)+'\n' for r in rows).encode())
        save(out/'canonical.json',raw)
        save(out/'commands.json',dict(scan=stats,fetch=fetch,align=ali))
        for cm in out.glob("*.cm"):cm.unlink()
        hashes={p:digest(out/p) for p in ("canonical.json","hit17.tsv","projection.json","dev2171_projection.json")}
    return dict(schedule=schedule,batches=len(stats["log"]),hashes=hashes,hits=len(rows),queries=len(seqs),families=len(raw['accessions']),
                empty=sum(not v for v in by_key.values()),mapped=len(mapping),
                renumbered=sum(a[1]!=a[2] for a in mapping),max_children=max(d['peak_children_threads'] for d in (stats,fetch,ali)))

