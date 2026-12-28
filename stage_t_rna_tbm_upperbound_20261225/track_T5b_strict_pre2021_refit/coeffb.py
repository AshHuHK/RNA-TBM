from commonb import *
D=load('LOCKED_T5B_PRE2021.json')
model={n:D[n]['ridge']for n in ('baseline','swap_only','grid_branch')}
def coef(n,raw):
 a=np.array(model[n]['coef'])
 return a/np.array(model[n]['std'])if raw else a
def compare(a,b):
 return dict(cosine=float(a@b/np.linalg.norm(a)/np.linalg.norm(b)),pearson=float(np.corrcoef(a,b)[0,1]),sign_agree=int((np.sign(a)==np.sign(b)).sum()),relative_l2=float(np.linalg.norm(b-a)/np.linalg.norm(a)),max_abs_delta=float(abs(b-a).max()))
summary={}
for m in ['swap_only','grid_branch']:
 summary[m]={('effective' if raw else 'standardized'):compare(coef('baseline',raw),coef(m,raw))for raw in (0,1)}
rows=[]
for i,k in enumerate(model['baseline']['keys']):
 row={'feature':k}
 for m in model:
  row[m+'_std']=model[m]['std'][i]
  row[m+'_coef']=float(coef(m,0)[i]);row[m+'_effective']=float(coef(m,1)[i])
  if m!='baseline':row[m+'_delta']=float((coef(m,0)-coef('baseline',0))[i])
 rows.append(row)
tsv('coefficients.tsv',rows)
save('coefficients.json',dict(summary=summary,rows=rows))
print(summary)
