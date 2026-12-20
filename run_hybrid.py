"""Compare incremental thresholds with identical gallery, winners and probes."""
from pathlib import Path
import numpy as np
from mufr.data import sha256
from mufr.frozen_data import ROOT, save_json
from mufr.hybrid import identity_maxima, budget_limit, register
from mufr.incremental import top3
from run_incremental import collect, FLOOR, read, OUT as PRIOR

OUT = ROOT/'results/hybrid'
PLAN = ROOT/'docs/hybrid_thresholds.json'
P = read(PLAN)


def calibrate(columns, order):
    reference = float(np.median(np.quantile(columns[:,order[:30]],.99,axis=0,method='higher')))
    worst = np.full(len(columns),-np.inf)
    limits, stages = [], {}
    for n,j in enumerate(order,1):
        limits.append(register(columns[:,j],reference,FLOOR))
        worst = np.maximum(worst,columns[:,j])
        if n%30:
            continue
        personal, adjusted = np.array(limits).T
        strict = personal.max()
        budget = budget_limit(worst,FLOOR)
        rules = dict(fixed=np.full(n,FLOOR),personal=personal,global_max=np.full(n,strict),
                     global_budget=np.full(n,budget),hybrid_max=np.maximum(budget,personal),
                     hybrid_tail=np.maximum(budget,adjusted))
        assert np.array_equal(np.maximum(strict,personal),rules['global_max'])
        assert all(np.all(columns[:,order[:n]] < rules[m]) for m in ('global_max','hybrid_max','hybrid_tail'))
        stages[str(n)] = {m:v.tolist() for m,v in rules.items()}
    return dict(reference=reference,stages=stages)


def evaluate(scores, rows, ordered, order, settings, trace):
    group,truth,view = (np.array([r[k] for r in rows]) for k in range(3))
    results = []
    for size,methods in settings['stages'].items():
        n = int(size)
        matrix = scores[:,order[:n]]
        index = matrix.argmax(axis=1)
        best = matrix[np.arange(len(matrix)),index]
        winner = np.array(ordered)[index]
        masks = {}
        for v in ('tight','masked'):
            for name in ('random','repeat','hard','staff','initial'):
                mask = (view==v) & (group==('staff' if name=='initial' else name))
                if name in ('staff','initial'):
                    mask &= np.isin(truth,ordered[:30 if name=='initial' else n])
                masks[name,v] = mask
        for method,limits in methods.items():
            accepted = best >= np.asarray(limits)[index]
            for (name,v),mask in masks.items():
                hits = accepted & mask
                wrong = hits & (winner!=truth)
                planned = dict(random=1600 if v=='masked' else 160,repeat=450,hard=150,staff=5*n,initial=150)[name]
                results.append(dict(size=n,method=method,group=name,view=v,n=planned,processed=int(mask.sum()),
                    correct=int((hits & (winner==truth)).sum()),wrong=int(wrong.sum()),
                    affected=len(set(truth[wrong])),rejected=planned-int(hits.sum())))
                if trace is not None and name!='initial':
                    for k in np.flatnonzero(wrong):
                        trace.append(dict(size=n,method=method,group=name,view=v,source=rows[k][3],
                            identity=int(truth[k]),winner=int(winner[k]),score=float(best[k]),threshold=limits[index[k]]))
    return results


def main():
    OUT.mkdir(exist_ok=True)
    gallery, rows = collect()
    ids = list(gallery)
    previous = read(PRIOR/'thresholds.json')
    assert previous['order']==ids
    cal = [r for r in rows if r[0]=='cal' and r[-1] is not None]
    probes = [r for r in rows if r[0]!='cal' and r[-1] is not None]
    assert not {r[1] for r in cal} & {r[1] for r in probes}
    def score(batch):
        q = np.stack([r[-1] for r in batch])
        return np.column_stack([top3(q,np.stack(gallery[i])) for i in ids])
    columns = identity_maxima(score(cal),[r[1] for r in cal])
    rng = np.random.default_rng(P['seed'])
    orders = [np.arange(90)] + [rng.permutation(90) for _ in range(P['shuffles'])]
    configs = [calibrate(columns,order) for order in orders]
    for n,rules in configs[0]['stages'].items():
        assert rules['personal']==[previous['snapshots'][n][str(i)] for i in ids[:int(n)]]
    lock = dict(ids=ids,calibration_ids=len(columns),orders=[o.tolist() for o in orders],configs=configs,
                hashes={str(p.relative_to(ROOT)):sha256(p) for p in
                        [PLAN,Path(__file__),ROOT/'mufr/hybrid.py',ROOT/'run_incremental.py',PRIOR/'thresholds.json']})
    path = OUT/'lock.json'
    if path.exists():
        assert read(path)==lock
    else:
        save_json(path,lock)
    scores = score(probes)
    errors, runs = [], []
    for i,(order,cfg) in enumerate(zip(orders,configs)):
        runs.append(evaluate(scores,probes,[ids[j] for j in order],order,cfg,errors if not i else None))
    prior = read(PRIOR/'metrics.json')
    for r in runs[0]:
        if r['method'] in ('fixed','personal','global_max'):
            assert dict(r,group='original30' if r['group']=='initial' else r['group']) in prior
    save_json(OUT/'metrics.json',runs[0])
    save_json(OUT/'sensitivity.json',runs[1:])
    save_json(OUT/'errors.json',errors)
    for n,rules in configs[0]['stages'].items():
        print(n,'budget',rules['global_budget'][0],'strict',rules['global_max'][0])
        for m in P['methods']:
            print(m,sum(t>rules['global_budget'][0] for t in rules[m]),
                  [(r['wrong'],r['correct']) for r in runs[0] if r['size']==int(n) and r['method']==m])


if __name__=='__main__':
    main()
