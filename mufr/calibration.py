"""Joint enrollment/threshold selection using development scores only."""
import csv
import math
import numpy as np

from mufr.evaluate import wilson_interval
from mufr.generalization.evaluation import summary


def read_predictions(path):
    with path.open() as stream:rows=list(csv.DictReader(stream))
    for row in rows:
        for name in ('employee','accepted'):row[name]=row[name]=='True'
        for name in ('score','distance','threshold_score'):
            row[name]=float(row[name]) if row[name] else None
        row['shots']=int(row['shots']);row['nearest_identity']=row['nearest_identity'] or None
    return rows


def threshold_for_far(rows,target):
    if not 0<=target<1:raise ValueError('FAR target must lie in [0,1)')
    scores=[r['score'] for r in rows if not r['employee'] and r['status']=='ok']
    if not scores or not np.isfinite(scores).all():
        raise ValueError('Finite successfully processed outsider scores are required')
    scores.sort(reverse=True)
    allowed=math.floor(target*len(scores))
    return float(np.nextafter(scores[allowed],np.inf))


def decide(rows,threshold):
    return [{**r,'threshold_score':threshold,
             'accepted':bool(r['status']=='ok' and r['score']>=threshold)} for r in rows]


def summarize(rows):
    result=summary(rows)
    outsiders=[r for r in rows if not r['employee'] and r['status']=='ok']
    result['successful_outsider_far_wilson95']=wilson_interval(sum(r['accepted'] for r in outsiders),len(outsiders))
    result['successful_outsiders']=len(outsiders)
    result['false_accepts']=sum(r['accepted'] for r in rows if not r['employee'])
    result['correct_accepts']=sum(r['accepted'] and r['nearest_identity']==r['identity'] for r in rows if r['employee'])
    result['wrong_employee_accepts']=sum(r['accepted'] and r['nearest_identity']!=r['identity'] for r in rows if r['employee'])
    result['generation_failed_probes']=sum(r['generation_status']=='generation_failed' for r in rows)
    return result


def select_operating_point(rows,shots,conditions,target):
    candidates=[]
    for count in shots:
        groups={condition:[r for r in rows if r['shots']==count and r['condition']==condition] for condition in conditions}
        threshold=max(threshold_for_far(group,target) for group in groups.values())
        metrics={condition:summarize(decide(group,threshold)) for condition,group in groups.items()}
        assert all(m['successful_outsider_far']<=target for m in metrics.values())
        candidates.append({'shots':count,'threshold':threshold,'metrics':metrics})
    selected=max(candidates,key=lambda c:(c['metrics']['masked']['correct_identity_accept_rate'],
                 (c['metrics']['raw']['correct_identity_accept_rate']+c['metrics']['tight']['correct_identity_accept_rate'])/2,
                 -c['shots'],c['threshold']))
    return selected,candidates
