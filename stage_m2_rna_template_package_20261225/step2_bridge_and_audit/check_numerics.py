"""Reproduce the first discrepancy without neural-network inference or dependence on the producer code."""
from audit_step1_pack import *
from audit_rank import medoids
from audit_pins import PINS
def main():
    root=Path(os.environ['STEP1']).resolve()
    out=Path('checks')
    doc=decode(rawfile(root,'m2_manifest.json',PIN))
    q=doc['entries'][3]
    e=unpack(rawfile(root,q['evidence_relpath'],q['evidence_sha256']))
    reg={r['row']:r for r in decode(rawfile(root,'pool/registry.json',doc['artifact_sha256']['pool/registry.json']))}
    sites=np.load(io.BytesIO(rawfile(root,'pool/observed.npy',doc['artifact_sha256']['pool/observed.npy'])),allow_pickle=False)
    pos=[]
    for j,maps in zip(e['nominated_rows'],e['four_maps']):
        m=maps[-1].astype(np.int64)
        x=sites[reg[j]['offset']+m,2].copy()
        x[m<0]=np.nan
        pos.append(x)
    x=np.asarray(pos,dtype='d')
    updated=np.zeros(len(x))
    for k in (1,2):
        wh=e['nominated_tier']==k
        if wh.any():
            updated[wh]=medoids(x[wh])
    delta=updated-e['feature_values'][:,-1]
    key=int(abs(delta).argmax())
    pairs=np.isfinite(x[:,None,:,0])&np.isfinite(x[None,:,:,0])
    short=np.triu((pairs.sum(2)>=3)&((pairs[:,:,:q['L']//2+1].sum(2)<3)|(pairs[:,:,q['L']//2:].sum(2)<3)),1)
    result=dict(numpy=np.__version__,key=q['key'],coordinates_sha=digest(x.tobytes()),evidence=q['evidence_sha256'],
                short_initial_overlaps=int(short.sum()),worst_delta=float(abs(delta[key])),pool_row=int(e['nominated_rows'][key]),
                replay=float(updated[key]),published=float(e['feature_values'][key,-1]),feature='medoid_tm')
    print(result)
    (out/('medoid_numpy_'+np.__version__+'.json')).write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
    main()
