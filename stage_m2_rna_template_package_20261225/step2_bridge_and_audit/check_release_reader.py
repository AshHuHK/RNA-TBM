"""Runtime index pass over the complete release, without running inference or reading labels."""
from collections import Counter
from pathlib import Path
import time, os, json
import torch
from audit_step1_pack import PIN
from rna_template_bridge import RNATemplateIndex,TemplatePolicy,choose_rows

def main():
    torch.set_num_threads(1)
    t=time.monotonic()
    x=RNATemplateIndex(os.environ['STEP1'],PIN)
    report=Counter()
    for s in x.doc['samples']:
        assert x.sample(s['split'],s['tag_or_pdb'],s['target_pdb'])==s
        for cp in s['copies']:
            d=x.entries[cp['key']]
            q,a=x.load(s['target_pdb'],cp['raw_seq'],d['query_date'])
            assert q is d and (a is None)==(d['K']==0)
            report['copies']+=1
            if s['split'].endswith('_Train'):
                for draw in range(8):
                    row,mask=choose_rows(q,TemplatePolicy(training=True),draw)
                    assert len(row)<=4 and all(q['hits'][i]['tier']=='std_le95'for i in row)
                    report['training_draws']+=1
    assert len(x._checked)==964
    report['keys']=len(x._checked)
    report['samples']=len(x.samples)
    report.update(hits=sum(q['K']for q in x.entries.values()))
    results=dict(passed=True,manifest=PIN,elapsed_s=time.monotonic()-t,**report)
    Path('checks/runtime_reader.json').write_text(json.dumps(results,indent=2)+'\n')
    print(results)
if __name__=='__main__':
    main()
