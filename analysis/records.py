"""Read this study's coded run records and reconstruct analytic variables."""
import json
import numpy as np
from .model import read, save, CONTRAST, TR


def conductance(data, scan, onset):
    meta = json.loads((data/scan['physio_json']).read_text())
    fs = float(meta['SamplingFrequency'])
    samples = np.loadtxt(data/scan['physio'], delimiter='\t')
    edges = np.flatnonzero((samples[1:, 1] > 2.5) & (samples[:-1, 1] <= 2.5)) + 1
    if (meta['Columns'] != ['eda', 'trigger'] or len(edges) < 22 or edges[0] != 1
            or not np.isclose(meta['StartTime'], -1/fs) or not np.isfinite(samples).all()):
        raise ValueError('Unexpected channel order or trigger origin in '+scan['physio'])
    levels = []
    for start in onset + 20*np.arange(4):
        i, j = [edges[0]+round((start+t)*fs) for t in (2, 15)]
        if j > len(samples):
            raise ValueError('Incomplete EDA window in '+scan['physio'])
        levels.append(np.median(samples[i:j, 0]))
    return np.array(levels)


def load(data, out, tables):
    people = read(data/'participants.tsv')
    persons = {p['participant_id']: p for p in people}
    weights = np.array([[float(q[t]) for t in 'OCEAN'] for q in read(data/'ocean_key.tsv')])
    scores, presses, trials, fd = {}, {}, [], []
    for pid, p in persons.items():
        record, = read(data/p['ocean_items'])
        items = np.array([int(record[f'q{i:02d}']) for i in range(1, 45)])
        w = weights
        scores[pid] = (items@w-4*np.minimum(w, 0).sum(0))/(4*np.abs(w).sum(0))*5
        if p['panel_3'] == '1':
            for b in read(data/pid/'func'/(pid+'_presses.tsv')):
                presses.setdefault((pid, int(b['run'])), []).append(float(b['from_trigger_s']))
    save(out/'ocean_scores.tsv', [dict(participant_id=k, **dict(zip('OCEAN', v)))
                                  for k, v in scores.items()])
    scans = read(data/('acquisitions.tsv' if tables else 'scans.tsv'))
    for row in scans:
        if row['status'] != 'inclus':
            continue
        pid, j = row['participant_id'], int(row['run'])
        ev = read(data/row['events'])
        ons = float(ev[0]['onset'])
        b = np.array(sorted(presses.get((pid, j), [])))
        starts = ons + 20*np.arange(3)
        btn = [b[(b >= x) & (b < x+20)] for x in starts]
        wait = np.array([v[0]-s if len(v) else 20. for s, v in zip(starts, btn)])
        if not np.allclose(wait, [float(x['wait_s']) for x in ev], atol=1e-7, rtol=0):
            raise ValueError('Event alignment mismatch in '+row['events'])
        if tables:
            summary, = read(data/row['eda'])
            levels = np.array([float(summary[k]) for k in ('word_1_uS','word_2_uS','word_3_uS','post_uS')])
        else:
            levels = conductance(data, row, ons)
        eda = np.array([levels[2]-levels[:2].mean(), levels[3]-levels[2]])
        mat = read(data/row['design'])
        def cols(names):
            return np.array([[float(m[name]) for name in names.split()] for m in mat])
        base = cols('constante derive rx ry rz tx ty tz')
        full = np.c_[cols('P1 P2 P3'), base]
        if mat[0]['d'] != '':
            full = np.c_[full, cols('d')]
        for q in read(data/row['confounds']):
            if q['FD_Power_mm'] not in ('', 'n/a'):
                fd.append(float(q['FD_Power_mm']))
        trials.append(dict(pid=pid, run=j, group=persons[pid]['condition'], onset=ons,
                           presses=btn, words=[x['word'] for x in ev], wait=wait, eda=eda,
                           levels=levels, omissions=int((wait[:2] >= 20).sum()), scan=row,
                           journal=ev[2], base=base, full=full, L=CONTRAST@np.linalg.pinv(full)[:3]))
    trials.sort(key=lambda r:(r['pid'], r['run']))
    if (len(persons), len(scans), len(trials), sum(map(len, presses.values()))) != (14,86,64,119):
        raise ValueError('Incomplete study. Check participant and acquisition indexes.')
    save(out/'run_measures.tsv', [dict(participant_id=r['pid'], run=r['run'], group=r['group'],
        target=r['words'][2], omissions=r['omissions'], **dict(zip(('wait1_s','wait2_s','wait3_s'),r['wait'])),
        **dict(zip(('word1_uS','word2_uS','word3_uS','post_uS'),r['levels'])),
        target_delta_uS=r['eda'][0], post_delta_uS=r['eda'][1]) for r in trials])
    inventory = dict(people=len(people), scans=len(scans), volumes=sum(int(r['volumes']) for r in scans),
        tasks=sum(r['task']=='task' for r in scans), tasks_included=len(trials),
        rest=sum(r['task']=='rest' for r in scans), presses=sum(map(len,presses.values())),
        FD_mean_mm=np.mean(fd), FD_max_mm=max(fd))
    if not tables:
        top = read(data/'topup.tsv')
        inventory.update(topup_pairs=len(top),
            lower_after=sum(float(q['corr_after']) < float(q['corr_before']) for q in top),
            max_p95_vox=max(float(q['p95_shift_voxels']) for q in top))
    save(out/'inventory.tsv',[inventory])
    return persons, scans, trials, scores


def panel(trials, h):
    ids = sorted({r['pid'] for r in trials if r['run'] == h})
    index = {(r['pid'], r['run']): i for i, r in enumerate(trials)}
    ix = np.array([[index[s, j] for j in range(1, h+1)] for s in ids])
    g = np.array([trials[i]['group']=='D' for i in ix[:, 0]])
    return ids, ix, g
