from pathlib import Path as P
import csv,json
r=P(__file__).resolve().parent
def rows(path):
 with path.open(encoding="utf8") as h:return list(csv.DictReader(h))
def read(path):return path.read_text()
import numpy as np
a=rows(r/'data/clean_alarm_summary.csv')
c=json.loads(read(r/'data/t08_calibration.json'))
rng=np.random.default_rng(20261218)
mu,sd=c['baseline_recall_mean'],c['baseline_recall_sd']
def charts(n,d,cov):
 y=rng.normal(mu,sd,(n,24));y[:,10:]-=d
 z=(mu-y.clip(0,1))/sd
 mask=rng.random(y.shape)<=cov
 e=h=np.zeros(n)
 A=[]
 for t in range(24):
  v=z[:,t];obs=mask[:,t]
  e=np.where(obs,.3*v+.7*e,e)
  h=np.where(obs,np.maximum(0,h+v-.5),h)
  if t>=6:A.append(np.where(obs,[v,e,h],-np.inf))
 return np.stack(A,axis=-1),24-mask.sum(1)
L=np.quantile(charts(20000,0,1)[0].max(2).clip(0),.95,axis=1)
print(L)
assert np.allclose(L,list(c['thresholds_sd_units'].values()))
for i in range(0,144,3):
 d=float(a[i]['shift_absolute']);cov=float(a[i]['coverage']);delay=int(a[i]['label_delay_months'])
 Z,missing=charts(2000,d,cov)
 for j,row in enumerate(a[i:i+3]):
  hit=Z[j]>L[j]
  first=np.where(hit.any(1),6+hit.argmax(1),-1)
  rates={'false_alarm_rate':((first>=6)&(first<(10 if d else 24))).mean(),'mean_unavailable_months':missing.mean(),'inconclusive_month_rate':missing.mean()/24}
  if d:
   elapsed=first[first>=10]-10+delay
   rates.update({'detection_probability_%dm'%w:(elapsed<=w).sum()/2000 for w in (3,6,12)})
   rates['median_detection_delay_months']=np.median(elapsed)
  for k,v in rates.items():assert abs(float(row[k])-v)<1e-9,(i,j,k,row[k],v)
print('144 cells matched')
