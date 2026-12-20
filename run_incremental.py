"""Replay gallery growth with disjoint calibration and test outsiders."""
from pathlib import Path
from collections import Counter
import numpy as np
from mufr.data import sha256
from mufr.frozen_data import ROOT, save_json
from mufr.incremental import top3, enroll, decide
from run_pose import load, read

OUT = ROOT/'results/incremental'
BASE = ROOT/'results/outsiders'
PLAN = ROOT/'docs/incremental_thresholds.json'
VIEWS = read(PLAN)['views']
FLOOR = read(ROOT/'results/pose_matching/lock.json')['selected']['threshold']


def collect():
    gallery, rows, sources = {}, [], {}
    for cohort in read(PLAN)['order']:
        jobs = load(cohort)
        outsiders = list(dict.fromkeys(j['identity'] for j in jobs if not j['employee']))
        assert len(outsiders)==20
        for j in jobs:
            if j['view'] not in VIEWS:
                continue
            identity = int(j['identity'].split(':')[-1])
            if j['role']=='gallery':
                if j['ok']:
                    gallery.setdefault(identity,[]).append(j['vec'])
                continue
            group = 'staff' if j['employee'] else ('cal' if j['identity'] in outsiders[:10] else 'repeat')
            rows.append((group,identity,j['view'],j['source_id'],j.get('vec')))
        assert len(gallery)==30*(read(PLAN)['order'].index(cohort)+1)
    screen = set(read(BASE/'screen.json')['selected'])
    random_index = 0
    for r in read(BASE/'sources.json'):
        if r['pool']=='random':
            group = 'random' if random_index%2 else 'cal'
            random_index += 1
        elif r['identity'] in screen and r['order']>0:
            group = 'hard'
        else:
            continue
        for v in read(BASE/'cache'/(r['source_id']+'.json')):
            rows.append((group,r['identity'],v['view'],r['source_id'],v['embedding']))
    assert random_index==3200
    for group,identity,view,source,_ in rows:
        assert sources.setdefault(identity,group)==group
    assert {i for i,g in sources.items() if g=='staff'}==set(gallery)
    assert Counter(sources.values())==dict(staff=90,cal=1630,random=1600,repeat=30,hard=50)
    return gallery, rows


def main():
    OUT.mkdir(exist_ok=True)
    gallery, rows = collect()
    ids = list(gallery)
    cal = np.stack([v for g,_,_,_,v in rows if g=='cal' and v is not None])
    assert np.allclose(np.linalg.norm(cal,axis=1),1,atol=1e-5)
    previous = {}
    snapshots = {}
    for n,employee in enumerate(ids,1):
        templates = np.stack(gallery[employee])
        previous = enroll(previous,str(employee),top3(cal,templates),FLOOR)
        if n%30==0:
            snapshots[str(n)] = previous
    lock = dict(floor=FLOOR,order=ids,snapshots=snapshots,calibration_n=len(cal),
                calibration_ids=sorted({i for g,i,*_ in rows if g=='cal'}),
                protocol=sha256(PLAN),algorithm=sha256(ROOT/'mufr/incremental.py'))
    path = OUT/'thresholds.json'
    if path.exists():
        assert read(path)==lock
    else:
        save_json(path,lock)
    valid = [r for r in rows if r[0]!='cal' and r[-1] is not None]
    q = np.stack([r[-1] for r in valid])
    assert np.allclose(np.linalg.norm(q,axis=1),1,atol=1e-5)
    scores = np.column_stack([top3(q,np.stack(gallery[i])) for i in ids])
    group,truth,view,source = (np.array([r[k] for r in valid]) for k in range(4))
    results, events = [], []
    for count in (30,60,90):
        members = ids[:count]
        limits = list(snapshots[str(count)].values())
        methods = dict(fixed=[FLOOR]*count,global_max=[max(limits)]*count,personal=limits)
        for method,thresholds in methods.items():
            idx,accepted = decide(scores[:,:count],thresholds)
            pred = np.asarray(members)[idx]
            for name in ('random','repeat','hard','staff','original30'):
                actual = 'staff' if name=='original30' else name
                staff = actual=='staff'
                allowed = ids[:30] if name=='original30' else members
                for v in VIEWS:
                    mask = (group==actual)&(view==v)
                    if staff:
                        mask &= np.isin(truth,allowed)
                    n = sum(g==actual and w==v and (not staff or i in allowed) for g,i,w,_,_ in rows)
                    hits = mask & accepted
                    wrong = hits & (pred!=truth)
                    record = dict(size=count,method=method,group=name,view=v,n=n,processed=int(mask.sum()),
                                  correct=int(sum(hits & (pred==truth))),wrong=int(wrong.sum()),
                                  affected=len(set(truth[wrong])),rejected=n-int(hits.sum()))
                    results.append(record)
                    if name!='original30':
                        for k in np.flatnonzero(wrong):
                            events.append(dict(size=count,method=method,group=name,view=v,source=str(source[k]),
                                               identity=int(truth[k]),winner=int(pred[k]),score=float(scores[k,idx[k]]),
                                               threshold=thresholds[idx[k]]))
    save_json(OUT/'metrics.json',results)
    save_json(OUT/'errors.json',events)
    print('Calibration probes',len(cal))
    for size,limits in snapshots.items():
        print(size, 'raised',sum(t>FLOOR for t in limits.values()),'maximum',max(limits.values()))
        for method in methods:
            print(method,[(r['group'],r['view'],r['correct'],r['wrong'],r['processed']) for r in results
                          if r['size']==int(size) and r['method']==method and r['group']!='original30'])


if __name__=='__main__':
    main()
