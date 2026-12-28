"""Locked evaluation of template sets, paired register transfers and blind controls."""
from eval_shared import *
dest=Path('evaluated')
def c1_common(r,s,x):
 # Shared resolved positions and the same reference copy, without gap filling.
 truth=x['coords_3bead'][:,2];a=r[:,2];b=s[:,2]
 ik=np.isfinite(a).all(1)&np.isfinite(b).all(1)&np.isfinite(truth).all(1)
 z={'n_common':int(ik.sum()),'common_fraction':float(ik.mean())}
 if ik.sum()>=3:
  z['common_geom']=mt.kabsch_rmsd(a[ik],truth[ik]);z['common_same_nw']=mt.kabsch_rmsd(b[ik],truth[ik])
  z['common_delta']=z['common_geom']-z['common_same_nw']
 return z
def score(x,prior,extras,scope,cache):
 k=x['tid'];n=x['length'];ret=prior[scope]
 check(ret['coords'],ret['coords_hash'])
 with np.load(ret['coords'])as f:buf={s:f[s]for s in f.files if not s.startswith('raw_')}
 chains={ch['chain_id']:ch['coords_3bead']for ch in x['all_chains']};assert chains
 rows=[]
 for arm in ('geom','same_nw','nw'):
  for j,t in enumerate(ret['nw_top20'if arm=='nw'else'top20']):
   p=buf[arm][j];mask=buf[arm+'_mask'][j];direct=buf[arm+'_direct'][j]
   assert buf[arm+'_tid'][j]==t['tid']
   tag=(rawbytes(p),rawbytes(mask),rawbytes(direct))
   if tag not in cache:
    m=mt.evaluate_prediction_against_query(p,x,mask)
    assert np.isfinite(m['rmsd_3bead'])
    y=chains[m['chain_id']][:,2];z=direct[:,2]
    a=np.isfinite(z).all(1);b=np.isfinite(y).all(1);c=a&b
    direct_tm=None
    if a.mean()>=.7 and m['tm_c1']>=.45:
     direct_tm=mt.tm_score_fixed_correspondence(z[c],y[c],L_norm=int(b.sum()))
    m.update(c1_direct=float(a.mean()),direct_tm_if_qualified=direct_tm,hit=int(direct_tm is not None and direct_tm>=.45))
    cache[tag]=m
   m=cache[tag]
   new=bool(t['nw_identity']<.55 and t['nw_seq_outside20']and t['nw_pdb_outside20'])
   score=next(z['score'] for z in extras[scope]['all_candidates']if z['arm']==arm and z['rank']==j+1)
   r=dict(id=k,scope=scope,arm=arm,rank=j+1,**{lab:t[lab] for lab in ('tid','date','L_t','nw_identity','nw_qcov','nw_seq_rank','nw_record_rank','nw_score','nw_seq_outside20','nw_pdb_outside20')},novel=int(new),novel_hit=int(new and m['hit']),hybrid_score=score,**m)
   if arm=='geom':
    r.update(screen_rank=t['screen_rank'],geom_score=t['score'],pred_tm=t['pred_TM'],raw_geom_rank=t['raw_geom_rank'],**c1_common(direct,buf['same_nw_direct'][j],x))
   rows.append(r)
 return rows
def run():
 D=val();dest.mkdir(exist_ok=True)
 ctrl={r['id']:r for r in load('BLIND_CONTROLS.json')}
 ix,step=map(int,sys.argv[1:3]);qids=sorted(D,key=lambda k:-D[k]['length'])
 for k in qids[ix::step]:
  assert active()
  target=dest/(k+'.json')
  if target.exists():continue
  source=load(Path('fold_search')/(k+'.json'));cache={};t=time.monotonic()
  rows={scope:score(D[k],source,ctrl[k],scope,cache)for scope in ('prior','cut2021')}
  dump(target,rows);log('checked',k,D[k]['length'],len(cache),time.monotonic()-t)
def rollup(q,r,ctrl,source,scope):
 z={arm:[e for e in r if e['arm']==arm]for arm in ('geom','same_nw','nw')}
 a={k:q[k]for k in ('id','pdb','v961_tpl','L')}
 for key in ('v961_ident','v961_rmsd','native_rmsd','best_rmsd','native_tm','native_lddt'):a[key]=float(q[key])
 a['L']=int(a['L']);a['scope']=scope
 a.update({k:source[k]for k in ('records','unique_sequences','screened')})
 def select(p):return z[p['arm']][p['rank']-1]
 for arm,t in z.items():
  assert len(t)==20
  a[arm+'_tid']=t[0]['tid'];pack(a,t[0],arm)
  a[arm+'_cov']=t[0]['c1_direct']
  a[arm+'_any_hit']=int(any(h['hit']for h in t))
  a[arm+'_hits']=sum(h['hit'] for h in t)
  a[arm+'_avg_tm']=average(t,'tm_c1')
  a[arm+'_avg_lddt']=average(t,'lddt_c1')
  a[arm+'_avg_rmsd']=average(t,'rmsd_3bead')
  a[arm+'_avg_cov']=average(t,'c1_direct')
  a[arm+'_max_tm']=max(h['tm_c1']for h in t)
  a[arm+'_top4']=min(h['rmsd_3bead']for h in t[:4])
  w=min(t,key=lambda h:h['rmsd_3bead']);a[arm+'_best20_tid']=w['tid'];a[arm+'_best20']=w['rmsd_3bead'];a[arm+'_best20_j']=w['rank']
  a[arm+'_best20_tm']=w['tm_c1']
 assert all(t['tid']==s['tid']for t,s in zip(z['geom'],z['same_nw']))
 a['register_geom_wins']=sum(t['rmsd_3bead']<s['rmsd_3bead']for t,s in zip(z['geom'],z['same_nw']))
 a['register_nw_wins']=sum(t['rmsd_3bead']>s['rmsd_3bead']for t,s in zip(z['geom'],z['same_nw']))
 a['register_tm_wins']=sum(t['tm_c1']>s['tm_c1']for t,s in zip(z['geom'],z['same_nw']))
 a['common_delta']=average(z['geom'],'common_delta');a['common_coverage']=average(z['geom'],'common_fraction')
 a['common_delta1']=z['geom'][0].get('common_delta')
 a['novel_geom_templates']=sum(t['novel']for t in z['geom'])
 a['novel_geom_hits']=sum(t['novel_hit']for t in z['geom'])
 a['novel_hit_ids']=','.join(t['tid']for t in z['geom']if t['novel_hit'])
 a['novel_no_nw']=int(a['novel_geom_hits']>0 and not a['nw_any_hit'])
 a['new_geometry_hit']=int(a['geom_any_hit']and not a['nw_any_hit'])
 a['highest_novel_tm']=max((t['tm_c1']for t in z['geom']if t['novel']),default=None)
 h=select(ctrl['hybrid']);a['hybrid_source']=h['arm'];a['hybrid_tid']=h['tid'];pack(a,h,'hybrid')
 a['hybrid4']=min(select(v)['rmsd_3bead']for v in ctrl['top4'])
 a['gate']=ctrl['gate']
 for p in ('rmsd','tm','lddt'):a['gate_'+p]=a[ctrl['gate']+'_'+p]
 a['diverse4_native']=min(a['native_rmsd'],*[select(v)['rmsd_3bead']for v in ctrl['top4'][:3]])
 a['geom_nw_40']=min(a['geom_best20'],a['nw_best20'])
 a['full60']=min(a['geom_nw_40'],a['same_nw_best20'])
 a['oracle_history_geom']=min(a['geom_best20'],a['v961_rmsd'])
 a['oracle_native_geom']=min(a['geom_best20'],a['native_rmsd'])
 a['oracle_both_geom']=min(a['geom_best20'],a['native_rmsd'],a['v961_rmsd'])
 return a
def stats(rows):
 keys=['v961_rmsd','native_rmsd','best_rmsd','native_tm','native_lddt','common_delta','common_delta1','common_coverage','hybrid_rmsd','hybrid_tm','hybrid_lddt','gate_rmsd','gate_tm','gate_lddt','hybrid4','diverse4_native','geom_nw_40','full60','oracle_history_geom','oracle_native_geom','oracle_both_geom']
 for a in ('geom','same_nw','nw'):keys.extend(a+'_'+s for s in ['rmsd','tm','lddt','cov','avg_rmsd','avg_tm','avg_lddt','avg_cov','top4','best20','max_tm'])
 counts=['novel_geom_hits','novel_geom_templates','new_geometry_hit','novel_no_nw','geom_any_hit','nw_any_hit','same_nw_any_hit','register_geom_wins','register_nw_wins','register_tm_wins']
 comparisons=[('geom_avg_tm','same_nw_avg_tm'),('geom_avg_rmsd','same_nw_avg_rmsd'),('geom_avg_lddt','same_nw_avg_lddt'),('geom_rmsd','same_nw_rmsd'),('geom_best20','nw_best20'),('geom_nw_40','nw_best20'),('gate_rmsd','native_rmsd'),('hybrid_rmsd','nw_rmsd')]
 return dict(n=len(rows),means=means(rows,keys),totals={k:sum(r[k]for r in rows)for k in counts},
  novel_queries={r['id']:r['novel_hit_ids']for r in rows if r['novel_geom_hits']},
  novel_no_nw_ids=[r['id']for r in rows if r['novel_no_nw']],
  new_geometry_hit_ids=[r['id']for r in rows if r['new_geometry_hit']],
  geom_beats_nw_at20=sum(r['geom_best20']<r['nw_best20']for r in rows),
  geom_beats_nw_at1=sum(r['geom_rmsd']<r['nw_rmsd']for r in rows),
  geom_beats_same_nw_at1=sum(r['geom_rmsd']<r['same_nw_rmsd']for r in rows),
  deltas={a+'__'+b:delta(rows,a,b) for a,b in comparisons})
def summarize():
 assert active()and load('UNLOCK.json')['lock']==sha('BLIND.sha256')
 ctrl={r['id']:r for r in load('BLIND_CONTROLS.json')}
 summary={};allhits=[]
 for scope in ('prior','cut2021'):
  rows=[]
  for q in readtsv('protenix_v05_val39_eval.tsv'):
   k=q['id'];hits=load(dest/(k+'.json'))[scope];assert len(hits)==60
   source=load(Path('fold_search')/(k+'.json'))[scope]
   rows.append(rollup(q,hits,ctrl[k][scope],source,scope));allhits.extend(hits)
  suffix=''if scope=='prior'else'_cut2021'
  tsv('protenix3d_fold_search_eval'+suffix+'.tsv',rows)
  summary[scope]={k:stats(h)for k,h in strata(rows).items()}
  log(scope,'n',len(rows),'novel',summary[scope]['low']['novel_queries'])
 assert len(allhits)==39*60*2
 tsv('protenix3d_fold_search_hits.tsv',allhits)
 dump('protenix3d_fold_search_summary.json',summary)
if __name__=='__main__':
 if '--summary'in sys.argv:summarize()
 else:run()
