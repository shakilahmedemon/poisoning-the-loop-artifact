"""Offline checks for the anonymous aggregate replication package."""
from pathlib import Path
from statistics import mean, stdev
import csv, hashlib, json, math
from collections import defaultdict

root = Path(__file__).resolve().parent
def check(ok, detail):
    if not ok:
        raise ValueError(detail)

def close(x, y):
    check(math.isclose(float(x), float(y), abs_tol=1e-10), (x,y))

def rows(name):
    with (root/'data'/(name+'.csv')).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

for line in (root/'SHA256SUMS').read_text().splitlines():
    digest, path = line.split('  ',1)
    check(hashlib.sha256((root/path).read_bytes()).hexdigest()==digest, path)

def key(row):
    return tuple(row[k] for k in ('variant','family','policy','seed'))

groups = defaultdict(list)
for r in rows('monthly'):
    groups[key(r)].append(r)
check(len(groups)==120, 'seed groups')
for series in groups.values():
    series.sort(key=lambda r:r['month'])
    check([r['month'] for r in series]==[f'2020-0{i}' for i in range(1,10)], 'calendar')

def endpoints(series, rule, delta):
    flags = [float(r['gap'])>delta and (rule!='D2' or float(r['lo'])>0)
             for r in series if rule!='D1' or int(r['n'])>=100]
    horizon = next((i for i,x in enumerate(flags) if not x),len(flags))
    return horizon, sum(flags), int(sum(x and (i==0 or not flags[i-1]) for i,x in enumerate(flags))>=2)

for name, count in [('definitions',600), ('seed_metrics',120)]:
    table = rows(name)
    check(len(table)==count, name)
    for r in table:
        series = groups[key(r)]
        values = endpoints(series,r.get('rule','D0'),float(r.get('delta',0.15)))
        for col,val in zip(('horizon','affected','recurrent'),values):
            check(int(r[col])==val,(key(r),col,val,r[col]))
        if name=='seed_metrics':
            close(r['mean_gap'],mean(float(t['gap']) for t in series))
            close(r['depth'],max(0,max(float(t['gap']) for t in series[:values[0]+1])))
for variant,policy,expected in [('V6/6','random',5.8),('V6/6','uncertainty',0.5),('V8/8','random',6.6)]:
    sample=[r for r in table if key(r)[:3]==(variant,'wacatac',policy)]
    close(mean(int(r['horizon']) for r in sample),expected)
    print(variant,policy,'mean horizon',expected,'recurrences',sum(int(r['recurrent']) for r in sample))
for r in rows('shared_calendar'):
    check(float(r['lo'])<=float(r['hi']),r)
for r in rows('natural_f1_verification'):
    for k in ('recall','f1'):
        check(abs(float(r['computed_'+k])-float(r['reported_'+k]))<=0.00000501,r)

months=rows('clean_metrics')
check(len(months)==11 and sum(int(r['n']) for r in months)==44000,'evaluation size')
for r in months:
    tp,fn,tn,fp = (int(r[k]) for k in ('tp','fn','tn','fp'))
    close(tp+fn+tn+fp,r['n'])
    for col,val in dict(precision=tp/(tp+fp),recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn),fpr=fp/(fp+tn)).items():
        close(r[col],val)
    eligible=[t for t in rows('clean_family_metrics') if t['month']==r['month'] and int(t['support'])>=20]
    close(len(eligible),r['eligible_families'])
    close(sum(int(t['tp']) for t in eligible)/sum(int(t['support']) for t in eligible),r['family_macro_recall_support_weighted'])
for r in rows('clean_metric_summary'):
    vals=[float(t[r['metric']]) for t in months]
    for col,fn in [('mean',mean),('min',min),('max',max),('sd',stdev)]:
        close(r[col],fn(vals))
cal=json.loads((root/'data/t08_calibration.json').read_text())
close(cal['baseline_recall_mean'],mean(float(r['recall']) for r in months))
print('Mean monthly recall', cal['baseline_recall_mean'])
alarms=rows('clean_alarm_summary')
check(len({tuple(r[k] for k in ('monitor','shift_absolute','coverage','label_delay_months')) for r in alarms})==len(alarms)==144,'alarm grid')
for r in alarms:
    close(r['runs'],cal['evaluation_runs'])
    check(0<=float(r['false_alarm_rate'])<=1,r)
    if float(r['shift_absolute'])==0:
        check(all(not r[f'detection_probability_{m}m'] for m in (3,6,12)), r)
        continue
    probs=[float(r[f'detection_probability_{m}m']) for m in (3,6,12)]
    check(0<=float(r['false_alarm_rate'])<=1 and 0<=probs[0]<=probs[1]<=probs[2]<=1,r)
hold=rows('clean_hold_next_month')
check(sum(r['phase']=='evaluation' for r in hold)==6,'evaluation holds')
for r in hold:
    for col,num,other in [('recall','tp','fn'),('family_recall','family_tp','family_fn'),('fpr','fp','tn')]:
        def rate(prefix):
            a,b=int(r[prefix+num]),int(r[prefix+other])
            return a/(a+b)
        close(r[col+'_delta_pp'],100*(rate('hold_')-rate('promote_')))
for policy,target in [('random',0.072),('uncertainty',0.170)]:
    vals=[float(r['recall_loss_pp']) for r in rows('clean_cost_paired_seed_effects')
          if r['policy']==policy and r['comparison']=='ordinary to clean_hold']
    check(len(vals)==5 and round(mean(vals),3)==target,policy)
for dataset,col,target in [('clean_filter_paired_seed_effects','recall',0.415),
                           ('clean_filter_paired_seed_effects','fpr',1.406),
                           ('clean_filter_wacatac_paired_recall','recall',0.645)]:
    vals=[float(r['filter_minus_comparator_'+col+'_pp']) for r in rows(dataset)
          if r['comparator']=='random_removal']
    check(len(vals)==5 and round(mean(vals),3)==target,dataset)
print('PASS: file integrity, historical endpoints, clean metrics, monitoring grid and hold outcomes')


# Paired contrast
from math import sqrt
pairs = rows('primary_contrast')
diff = []
for k in range(10):
    part = [r for r in rows('seed_metrics') if r['seed']==str(k) and r['variant']=='V6/6' and r['family']=='wacatac']
    v = {r['policy']:int(r['horizon']) for r in part}
    diff.append(v['random']-v['uncertainty'])
    close(pairs[k]['difference'],diff[-1])
err = stdev(diff)*2.2621571628540993/sqrt(10)
print('Paired mean and 95% t interval:',mean(diff),mean(diff)-err,mean(diff)+err)
for i,x in enumerate(diff):
    close(pairs[i]['leave_one_out'],mean(diff[:i]+diff[i+1:]))

ref = {x['gate']+'_'+x['mode']+'_'+str(float(x['q'])):x for x in rows('inference_comparison')}
blocks=defaultdict(list)
for item in rows('influence'):
    blocks[item['omit']].append(item)
check(len(ref)==11 and set(blocks)=={'None',*map(str,range(10))},'omission coverage')
means,adjusted=[],[]
for omit,group in blocks.items():
    check(len(group)==11 and {x['comparison'] for x in group}==set(ref),'gate coverage')
    prev=0
    for j,x in enumerate(sorted(group,key=lambda x:float(x['p']))):
        prev=min(1,max(prev,(11-j)*float(x['p'])))
        close(prev,float(x['holm']))
        if omit=='None':
            for k1,k2 in [('mean','mean10'),('p','p10'),('holm','holm10')]:
                close(float(x[k1]),float(ref[x['comparison']][k2]))
        elif x['comparison']=='cade_perclass_0.2':
            means.append(float(x['mean']))
            adjusted.append(prev)
check([round(x,4) for x in (min(means),max(means),min(adjusted),max(adjusted))]==[0.0589,0.0794,0.0465,0.2226],'sensitivity range')
check(sum(x<0.05 for x in adjusted)==2,'sensitivity count')
print('PASS: 121 gate summaries and 11 Holm families')

from itertools import product
from math import sqrt

def option_rows(name):
    with (root/'option_c'/name).open(newline='',encoding='utf-8-sig') as fp:
        return list(csv.DictReader(fp))

def condition(row):
    return (int(row['monthly_positives']),float(row['coverage']),
            int(row['delay_months']),row['monitor'])

conditions=set(product([20,50,100],[.5,1.],[0,1,2],['monthly','ewma']))
keys={c+(d,) for c in conditions for d in [0.,.05,.10]}
calibration=option_rows('calibration.csv')
check(len(calibration)==36 and {condition(x) for x in calibration}==conditions,'Option C calibration grid')
for x in calibration:
    check(int(x['runs'])==20000 and 0<=int(x['exceedances'])<=1000,'Option C calibration counts')
def key_c(x):
    return condition(x)+(float(x['recall_drop']),)
assessment=option_rows('assessment.csv')
interval_rows=option_rows('intervals.csv')
check(len(assessment)==108 and {key_c(x) for x in assessment}==keys,'Option C assessment grid')
check(len(interval_rows)==108 and {key_c(x) for x in interval_rows}==keys,'Option C intervals grid')
intervals={key_c(x):x for x in interval_rows}
lookup={}
for x in assessment:
    n=int(x['runs'])
    k=int(x['alarmed_runs'])
    missing=int(x['inconclusive_runs'])
    rate=k/n
    check(n==5000 and k+int(x['no_alarm_runs'])==n,'Option C outcome counts')
    check(0<=missing<=n-k and k<=int(x['total_alerts'])<=int(x['scored_checks'])<=4*n,'Option C check counts')
    close(rate,float(x['alarm_probability']))
    y=intervals[key_c(x)]
    check(all(y[k]==v for k,v in x.items()),'Option C aggregate copy')
    for prop,stem in [(rate,'alarm'),(missing/n,'inconclusive')]:
        z=1.959963984540054
        div=1+z*z/n
        center=(prop+z*z/(2*n))/div
        radius=z*sqrt(prop*(1-prop)/n+z*z/(4*n*n))/div
        close(max(0,center-radius),float(y[stem+'_lo']))
        close(min(1,center+radius),float(y[stem+'_hi']))
    lookup[key_c(x)]=x
for k,expected in [((20,.5,2,'monthly',.05),373),((20,.5,2,'ewma',.05),602),
                   ((100,1.,0,'monthly',.05),3305),((100,1.,0,'ewma',.05),4211)]:
    check(int(lookup[k]['alarmed_runs'])==expected,'Option C reported count')
check(int(lookup[(20,.5,2,'monthly',.05)]['inconclusive_runs'])==316,'Option C reported no-check count')
print('PASS: Option C grid, Wilson intervals and selected outcomes')

seen=set()
factors={'support':(0,20,100),'coverage':(1,.5,1.),'delay':(2,2,0)}
for x in option_rows('one_factor_contrasts.csv'):
    a=(int(x['support_from']),float(x['coverage_from']),int(x['delay_from']),x['monitor'])
    b=(int(x['support_to']),float(x['coverage_to']),int(x['delay_to']),x['monitor'])
    factor=x['factor']
    idx,lo,hi=factors[factor]
    check(a[idx]==lo and b[idx]==hi and all(a[i]==b[i] for i in range(4) if i!=idx),'Option C one-factor match')
    check((factor,a) not in seen,'Option C repeated contrast')
    seen.add((factor,a))
    for drop,field,col in [(.05,'alarmed_runs','detection_change_pp'),(0.,'alarmed_runs','false_alarm_change_pp'),(.05,'inconclusive_runs','inconclusive_change_pp')]:
        expected=(int(lookup[b+(drop,)][field])-int(lookup[a+(drop,)][field]))*100/5000
        close(float(x[col]),expected)
check(len(seen)==42,'Option C contrast coverage')
print('PASS: 42 Option C matched one-factor contrasts')
