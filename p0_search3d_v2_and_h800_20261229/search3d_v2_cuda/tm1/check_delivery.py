"""Offline receipt audit. Does not load GPU runtime or consult a test panel."""
import isolation
from common import *
from dev54 import read_inputs
from geometry import Bank
from collections import Counter
def read(name):return json.loads(Path('..',name+'.json').read_bytes())
def checked_unique(rows,b,limit,seen=()):
    pp={b.keys[j][0]for j in seen};uu={b.keys[j][1]for j in seen}
    out=[]
    for j in rows:
        p,u=b.keys[j]
        if p not in pp and u not in uu:
            out.append(j);pp.add(p);uu.add(u)
            if len(out)==limit:break
    return out
def check(rows,b,m):
    total=0;miss=Counter()
    require(len(rows)==54,'coverage')
    for i,r in enumerate(rows):
        q=m['queries'][i];l=m['legal'][q['tid']]
        f=r['exhaustive'];ids=l['legal_rows']
        require(q['tid']==r['tid']and i==r['q_idx']and ids==f['rows']and r['legal_rows_sha256']==l['legal_rows_sha256'],'identity')
        total+=len(ids)
        a=dict(zip(ids,f['coarse_tm']));d=dict(zip(ids,f['fine_tm']))
        skips=dict(zip(ids,f['skip']));best=dict(zip(ids,f['best']))
        require(len(ids)==len(a)==len(d)==len(skips)==len(best),'truncation')
        require(all(0<=a[j]<=d[j]<=1 and (best[j]==-1)==(a[j]==d[j])and len(skips[j])==12 and set(skips[j])<={0,1,2,3,4,6,7,8}for j in ids),'exhaustive')
        order=sorted(ids,key=lambda j:(-a[j],j))
        ref=checked_unique(sorted(ids,key=lambda j:(-d[j],j)),b,4)
        require(f['top4_rows']==ref,'full top4')
        for name in ['coarse_tm1','G1_tm1','G1_tm1_raw128','exhaustive']:
            h=r[name]
            rows=ids
            score=a if name=='coarse_tm1'else d
            if name.startswith('G1'):
                if name=='G1_tm1_raw128':pred=order[:128]
                else:
                    pref=order[:64];plus=checked_unique(order[64:],b,64,pref)
                    pred=(pref+plus+[j for j in order[64:]if j not in plus])[:128]
                require(h['top128']==pred and h['top128_tids']==[b.ids[j]for j in pred],'prefix')
                require(h['continuation']==[],'unexpected dev continuation')
                rows=pred
                require(rows==[x['row'] for x in h['refined']],'refinement set')
                for z in h['refined']:
                    j=z['row']
                    require((a[j],d[j],best[j],skips[j])==(z['coarse_tm'],z['fine_tm'],z['best'],z['skip']),'candidate')
                miss[name+'1']+=ref[0]not in rows
                miss[name+'4']+=len(set(ref)-set(rows))
            top=checked_unique(sorted(rows,key=lambda j:(-score[j],j)),b,4)
            require(h['top4_rows']==top==[x['row']for x in h['top4']],'top4')
            for x in h['top4']:
                j=x['row']
                require(x['score']==score[j]and b.ids[j]==x['tid'],'top score')
                ix=np.asarray(x['mapping'],int).reshape(-1,2)
                require((np.diff(ix,axis=0)>0).all()and(ix>=0).all(),'monotonicity')
                require((b.data[j][2][ix[:,1]]>=0).all()and(b.data[q['pool_row_id']][2][ix[:,0]]>=0).all(),'mapped to missing')
    require(total==39834,'total')
    return dict(miss)
def main():
    dev=read('dev54_tm1_results')
    a,m,pins=read_inputs();b=Bank(a);rows=dev['queries']
    misses=check(rows,b,m)
    us=json.loads(Path(os.environ['DIAG']).read_bytes())
    require(sha(os.environ['DIAG'])==dev['us_sha']=='f66f648c9b262f235ddadd834a3b9abc253b37877adcf4ef1a5429bc584b9235','US diagnostic')
    require(len(rows)==len(us['queries'])==54,'queries')
    for k in ['G1_tm1','G1_tm1_raw128']:
        result=dev['summary'][k]
        for key,target in [('vs_us',[r['top4_rows']for r in us['queries']]),('vs_exhaustive',[r['exhaustive']['top4_rows']for r in rows])]:
            values=Counter()
            for r,ref,u in zip(rows,target,us['queries']):
                require(r['tid']==u['tid'] and r['reference_compare']['usalign_tm']==u['top1']['tm'],'US reference binding')
                h=r[k];short=h['top128'];final=h['top4_rows']
                values['stage1_hit1']+=int(ref[0]in short)
                values['stage1_hit4']+=len(set(ref)&set(short))
                values['stage2_exact1']+=int(ref[0]==final[0])
                values['stage2_hit4']+=len(set(ref)&set(final))
            for metric,value in values.items():
                require(value==result[key][metric]['num'],'recall')
            print(k,key,dict(values))
        require(abs(np.mean([r[k]['top4'][0]['score']for r in rows])-result['top1_tm'])<1e-14,'mean')
    cap=read('h800_pool8182_tm1_probe')
    v=cap['rows']
    require(len(v)==8182 and sum(x['orig_len']>768 for x in v)==sum('fine_tm'in x for x in v)==65,'coverage')
    require(sum(x.get('fine_tm',0.)>=x['coarse_tm'] for x in v if x['orig_len']>768)==65,'long')
    require([x['row']for x in v if x['m']<3]==cap['observed_rejected_rows'] and all((x['m']<3)==(x['coarse_tm']is None)for x in v),'explicit reject')
    a0=read('a0_tm1_parity_report')
    require(a0['status']=='PASS'and a0['mismatches']==0 and a0['ptxas_report']==sha('../ptxas_tm1_report.json'),'parity')
    require(sha('../libsearch3d_v2_tm1_gpu.so')==a0['library']==cap['library_sha']==dev['library_sha']==read('ptxas_tm1_report')['library_sha256'],'library')
    require(read('verify_tm1_fine_report')['mismatches']==0 and read('tm1_pair_audit')['mismatches_scalar_warp_tile']==0,'fine')
    require(all(dev[k]==v for k,v in pins.items()),'pins')
    print('PASS dev54, 39834 pairs, 864 original-index maps, US top1 checks, counters, library pins')
if __name__=='__main__':main()
