"""Replay E0/E1, then evaluate hard agreement and score fusion."""
import numpy as np

from extract_upper import ROOT, read, save_json, sha256, collect
from run_upper import OUT as PRIOR, feature_batches, score_matrix, metrics
from mufr.incremental import top3
from mufr.fusion import combine, strict_limit, decide
from verify_outsiders import upper as upper95

OUT = ROOT/'results/fusion'
PROTOCOL = ROOT/'docs/fusion_protocol.json'


def evaluate():
    OUT.mkdir(exist_ok=True)
    weights = read(PROTOCOL)['weights']
    items, features, _ = feature_batches()
    gallery, rows = collect()
    ids = np.array(list(gallery))
    assert list(gallery) == read(ROOT/'results/hybrid/lock.json')['ids']
    valid = [r for r in rows if r[-1] is not None]
    lookup = {(r['source'], r['view']): j for j, r in enumerate(items)}
    probes = [lookup[s, v] for g, i, v, s, _ in valid]
    assert len(set(probes)) == len(valid)
    for j, (g, i, *_) in zip(probes, valid):
        assert (items[j]['group'], items[j]['identity']) == (g, i)
    query = np.stack([r[-1] for r in valid])
    full = np.column_stack([top3(query, np.stack(gallery[i])) for i in ids])
    upper = score_matrix(features, items, ids, probes)
    cal = np.array([r[0] == 'cal' for r in valid])
    test_ids = {r[1] for r in rows if r[0] != 'cal'}
    assert not {r[1] for r in rows if r[0] == 'cal'} & (test_ids | set(gallery))
    prior = read(PRIOR/'thresholds.json')
    assert int(cal.sum()) == prior['calibration_processed']
    limits = {m: prior['thresholds'][m] for m in ('E0', 'E1')}
    for name, w in weights.items():
        limits[name] = strict_limit(combine(full[cal], upper[cal], w))
    lock = dict(protocol=sha256(PROTOCOL), prior=sha256(PRIOR/'thresholds.json'),
                calibration_processed=int(cal.sum()), thresholds=limits, weights=weights)
    path = OUT/'thresholds.json'
    if path.exists() and read(path) != lock:
        raise ValueError('Frozen fusion configuration changed')
    save_json(path, lock)
    decisions = decide(full, upper, ids, limits, weights)
    assert all(not accepted[cal].any() for _, accepted, _ in decisions.values())
    index = {(r[3], r[2]): j for j, r in enumerate(valid)}
    records = []
    for g, i, v, source, _ in rows:
        if g == 'cal':
            continue
        k = index.get((source, v))
        for method, (pred, accept, scores) in decisions.items():
            records.append(dict(group=g, identity=i, view=v, source=source, method=method,
                                processed=k is not None, winner=int(pred[k]) if k is not None else None,
                                accepted=bool(k is not None and accept[k]),
                                score=float(scores[k]) if k is not None else None))
    def controls(data):
        return [r for r in data if r['method'] in ('E0', 'E1')]
    assert controls(records) == controls(read(PRIOR/'decisions.json'))
    save_json(OUT/'decisions.json', records)
    cases = [r for r in records if r['source'] in ('out_153896','out_085196') and r['view']=='masked']
    assert len(cases) == 2 * len(decisions)
    save_json(OUT/'cases.json', cases)
    stats = {}
    for g in ('random','hard','repeat','staff'):
        for v in ('masked','tight'):
            group = [r for r in records if r['group']==g and r['view']==v]
            result = stats[g+'_'+v] = {}
            for m in decisions:
                subset = [r for r in group if r['method']==m]
                if m == 'E0':
                    ref = subset
                assert [r['source'] for r in ref] == [r['source'] for r in subset]
                def positives(data):
                    return {r['source'] for r in data if r['accepted'] and
                            (g!='staff' or r['identity']==r['winner'])}
                old, new = positives(ref), positives(subset)
                row = result[m] = dict(**metrics(subset), lost=len(old-new), gained=len(new-old))
                if g == 'random':
                    assert len({r['identity'] for r in subset}) == len(subset)
                    row['upper95'] = upper95(row['wrong'], row['processed'])
            print(g, v, {m:(r['correct'],r['wrong']) for m,r in result.items()})
    save_json(OUT/'metrics.json',stats)


if __name__ == '__main__':
    evaluate()
