"""Pre-outcome decisions for T5. All choices fixed without loading evaluation labels."""
from core3 import *
pipeline=['A_NW','A_RiNALMo','A_RfamSoftPP','A_PairC2F','A_DualGeom','Dual_Ridge','Reranker']
stages={s:['dual',i]for i,s in enumerate(pipeline[:5])}
stages.update(Pair_Ridge=['pair',3],Dual_Ridge=['ridge',4],Reranker=['combo',4],SeqOnly_NW=['seq',0],SeqOnly_PairRidge=['pure',3])
tests=list(zip(pipeline,pipeline[1:]))+[
 ('A_NW','Reranker'),('SeqOnly_NW','SeqOnly_PairRidge'),('A_NW','SeqOnly_PairRidge'),
 ('A_PairC2F','Pair_Ridge'),('Pair_Ridge','Dual_Ridge'),('SeqOnly_PairRidge','Reranker'),
 ('SeqOnly_PairRidge','Pair_Ridge'),('Reranker','Protenix'),('Reranker','Gate'),('Protenix','Gate'),
 ('Protenix','Oracle'),('Reranker','Oracle'),('Gate','Oracle')]
cohorts={'ALL47':47,'SINGLE_CHAIN_29':29,'SC_HOMOLOG_12':12,'SC_STRICTLY_NOVEL_17':17,'MULTICHAIN_18':18,'NO_DEV_PDB_27':27,'NO_DEV_PDB_OR_EXACT_SEQ_22':22}
if __name__=='__main__':
 assert not Path('PLAN.json').exists() and not Path('BLIND_POST22.sha256').exists()
 save('PLAN.json',dict(utc=now(),primary='ALL47, 20 templates, A_NW to Reranker, Rank-1 compact 3-bead RMSD. No mosaic, no tuning, no retraining.',secondary='Budget 40 and all other contrasts are descriptive. No multiple comparison correction. Reuse of T3 development candidates precludes a clean out-of-time claim.',cohorts=cohorts,stages=stages,pipeline=pipeline,paired_ref_to_new=tests,matched='All nested dual-list candidates. Equal query weight, no winner selection for candidate-level comparison. W/T/L by candidate and by query separately.',rank1='Fixed order. Protenix selects maximum ranking_score.',best='Min compact RMSD among first four templates or five Protenix samples. Same candidate and same homomer for all its metrics. Gate chooses source by rank-1 confidence before outcome scoring. Oracle picks lower RMSD between sources, ties TBM.',router='Protenix if pLDDT >= 50 and pTM >= 0.33 else Reranker',metrics='scripts/tbm_metrics.py, min finite 3-bead RMSD over deposited copies. Protenix mask all true. TBM mask and coverage as produced by compact interpolation.',metric_sha256=digest(T/'scripts/tbm_metrics.py'),geometry_sha256=digest(T/'scripts/tbm_geometry_ext.py'),bootstrap=dict(n=10000,seed=161,unit='whole PDB, one observation per PDB in this panel, paired percentile 95% CI, positive = improvement',direction=dict(rmsd_3bead=-1,rmsd_mapped_3bead=-1,tm_c1=1,lddt_c1=1,coverage=1))))
