"""Evaluate paired upper-face ablations without selecting on test decisions."""
import numpy as np
from extract_upper import OUT, ROOT, read, collect, sha256, save_json
from mufr.upper_face import both
from mufr.incremental import top3


def feature_batches():
    cfg = read(OUT/'config.json')
    for name,digest in cfg['hashes'].items():
        assert sha256(ROOT/name)==digest
    items = read(OUT/'manifest.json')
    blocks = []
    for i in range(0,len(items),200):
        with np.load(OUT/cfg['cache']/f'{i}.npz') as z:
            blocks.append((z['upper'],z['eye']))
    upper,eye = [np.concatenate(values) for values in zip(*blocks)]
    assert len(items)==len(upper)==len(eye)
    for x in (upper,eye):
        assert np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-5)
    return items, upper, eye


def score_matrix(features,items,ids,probe):
    by_id = {i:[] for i in ids}
    for j,r in enumerate(items):
        if r['group']=='gallery':
            by_id[r['identity']].append(j)
    query = features[probe].astype(float)
    return np.column_stack([top3(query,features[by_id[i]].astype(float)) for i in ids])


def metrics(rows):
    ok = [r for r in rows if r['processed']]
    staff = rows[0]['group']=='staff'
    wrong = [r for r in ok if r['accepted'] and r['winner']!=r['identity']]
    correct = sum(r['accepted'] and r['winner']==r['identity'] for r in ok)
    return dict(n=len(rows),processed=len(ok),correct=correct,wrong=len(wrong),
                affected=len({r['identity'] for r in wrong}),rejected=len(rows)-correct-len(wrong),
                rate=correct/len(rows) if staff else len(wrong)/len(ok),
                all_rate=(correct if staff else len(wrong))/len(rows))


def main():
    items, upper, eye = feature_batches()
    gallery,rows = collect()
    prior = read(ROOT/'results/hybrid/lock.json')
    assert prior['ids']==list(gallery)
    ids = np.array(prior['ids'])
    limits = prior['configs'][0]['stages']['90']
    lookup = {(r['source'],r['view']):j for j,r in enumerate(items)}
    valid = [r for r in rows if r[-1] is not None]
    probes = [lookup[source,v] for g,i,v,source,_ in valid]
    assert len(set(probes))==len(valid)
    for j,(g,i,v,source,_) in zip(probes,valid):
        assert (items[j]['group'],items[j]['identity'])==(g,i)
    query = np.stack([r[-1] for r in valid])
    matrices = {'E0':np.column_stack([top3(query,np.stack(gallery[i])) for i in ids]),
                'E1':score_matrix(upper,items,ids,probes),'E2':score_matrix(eye,items,ids,probes)}
    cal = np.array([r[0]=='cal' for r in valid])
    assert not {r[1] for r in rows if r[0]=='cal'} & {r[1] for r in rows if r[0]!='cal'}
    thresholds = {'E0':limits['global_max'][0]}
    for m in ('E1','E2'):
        thresholds[m] = float(np.nextafter(matrices[m][cal].max(),np.inf))
    assert all(np.all(x[cal]<thresholds[m]) for m,x in matrices.items())
    lock = dict(thresholds=thresholds,calibration_processed=int(cal.sum()),inputs=sha256(OUT/'config.json'),
                prior=sha256(ROOT/'results/hybrid/lock.json'))
    if (OUT/'thresholds.json').exists():
        assert read(OUT/'thresholds.json')==lock
    save_json(OUT/'thresholds.json',lock)
    decisions = {}
    for m,x in matrices.items():
        winner = x.argmax(axis=1)
        best = x.max(axis=1)
        decisions[m] = (ids[winner],best>=thresholds[m],best)
    full,passed,best = decisions['E0']
    eyes,eye_ok,_ = decisions['E2']
    decisions['E3'] = full,both(full,passed,eyes,eye_ok),best
    decisions['agree'] = full,passed & (eyes==full),best
    decisions['hybrid'] = full,best>=np.array(limits['hybrid_tail'])[matrices['E0'].argmax(axis=1)],best
    index = {(r[3],r[2]):j for j,r in enumerate(valid)}
    records = []
    for g,i,v,source,vec in rows:
        if g=='cal':
            continue
        k = index.get((source,v))
        for method,(pred,accept,scores) in decisions.items():
            records.append(dict(group=g,identity=i,view=v,source=source,method=method,
                          processed=k is not None,winner=int(pred[k]) if k is not None else None,
                          accepted=bool(k is not None and accept[k]),score=float(scores[k]) if k is not None else None))
    save_json(OUT/'decisions.json',records)
    stats = {}
    for group in ('random','hard','repeat','staff'):
        for view in ('masked','tight'):
            subset = [r for r in records if r['group']==group and r['view']==view]
            ref = [r for r in subset if r['method']=='E0']
            result = {}
            for m in decisions:
                current = [r for r in subset if r['method']==m]
                assert [r['source'] for r in ref]==[r['source'] for r in current]
                def positive(r):
                    return r['accepted'] and (group!='staff' or r['identity']==r['winner'])
                result[m] = dict(**metrics(current),
                        lost=sum(positive(a) and not positive(b) for a,b in zip(ref,current)),
                        gained=sum(not positive(a) and positive(b) for a,b in zip(ref,current)))
            stats[group+'_'+view] = result
            print(group,view,{k:(r['correct'],r['wrong']) for k,r in result.items()})
    save_json(OUT/'metrics.json',stats)
    print(thresholds)
    cases = [r for r in records if r['source'] in ('out_153896','out_085196') and r['view']=='masked']
    assert len(cases)==12
    save_json(OUT/'cases.json',cases)
    for r in cases:
        print(r['identity'],r['method'],r['winner'],round(r['score'],4),r['accepted'])


if __name__=='__main__':
    main()
