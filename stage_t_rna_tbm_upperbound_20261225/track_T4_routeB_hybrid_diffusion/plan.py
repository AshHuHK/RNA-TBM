from common import *
guard()
assert active() and not Path('LOCKED_T4_CONFIG.json').exists()
scripts=['gate_p.py','physics.py','measure.py','routing.py','anchors.py','audit_transfer.py','observed.py','ss_mask.py','val_input.py','infer.py','branch.py','common.py','plan.py','check_guidance.py']
for p in scripts:compile(Path(p).read_text(),p,'exec')
dump('GATE_PLAN.json',dict(scripts=scripts,utc=now(),prior='Pilot raw and diffusion baselines use one NW template per held-out PDB. Rank per candidate arm by native ranking_score. Choose B1 and B2 by highest mean pilot utility. Compare B12 as one combination. No validation structure or previous outcome input.',utility='0.29*TM + 0.24*lDDT + 0.27/(1+RMSD/12) + 0.12/(1+hole_RMSD/12) + 0.05*observed_bond_pass + 0.03*exp(-observed_clashes_per_k/10). Use full RMSD if no resolved hole.',rule='Three threshold presets on training-pilot utility with central first on ties. Fixed formula and guard conditions in routing.py.',validation='5 samples per route x 2 sources per validation sequence, native five samples and two compact transfers. No further adjustment. Same source for ranking comparison chosen using blind signals.'))
lock('GATE_PLAN.sha256',[*scripts,'GATE_PLAN.json','GUIDANCE_TESTS.json','pilot/grid.json'])
