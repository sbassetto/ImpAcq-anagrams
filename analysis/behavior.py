"""H1, H2, oral annotations, within-list personality associations and Tables 1–3, A1."""
from itertools import permutations
import numpy as np
from scipy.stats import t
from .records import panel
from .model import assignments, holm, omission_effect, read, save, trajectories

OUTCOMES = ['wait_s', 'target_delta_uS', 'post_delta_uS']


def ci(x, g):
    v, w = [x[k].var(ddof=1)/k.sum() for k in (g, ~g)]
    df = (v+w)**2/(v*v/(g.sum()-1)+w*w/((~g).sum()-1))
    limits = x[g].mean()-x[~g].mean()+np.array([-1, 1])*t.ppf(.975, df)*np.sqrt(v+w)
    return dict(low95=limits[0], high95=limits[1])


def personality(scores, wait, g, h):
    def centered(a, b):
        z = a.copy().astype(float)
        for k in (b, ~b):
            z[k] -= z[k].mean(0)
        return z/np.linalg.norm(z, axis=0)
    raw = np.c_[scores, wait]
    z = centered(raw, g)
    r = z[:, -1] @ z[:, :5]
    loo = []
    for i in range(len(g)):
        a = centered(np.delete(raw, i, axis=0), np.delete(g, i))
        loo.append(a[:, -1] @ a[:, :5])
    parts = []
    for k in (g, ~g):
        a = z[k]
        parts.append(a[list(permutations(range(len(a)))), -1] @ a[:, :5])
    rows = []
    for j, trait in enumerate('OCEAN'):
        u = parts[0][:, None, j] + parts[1][None, :, j]
        p = (abs(u) >= abs(r[j])-1e-12).mean()
        vals = np.array(loo)[:, j]
        rows.append(dict(runs=h, trait=trait, r=r[j], p=p, permutations=u.size,
                         loo_min=vals.min(), loo_max=vals.max(), bonferroni310=min(1., 310*p)))
    return rows


def reporting(x, e, g, timing):
    m = assignments(g)
    answer = x < 20
    sums = (x*answer).sum(1)
    counts = answer.sum(1)
    diff = (m@sums)/(m@counts) - ((1-m)@sums)/((1-m)@counts)
    rows = []
    for k, label in [(g, 'D'), (~g, 'C')]:
        present = answer[k]
        again = present & np.maximum.accumulate(~present, axis=1)
        retry = present & (e[k] == 2)
        rows.append(dict(timing=timing, group=label, targets=present.size, missed=(~present).sum(),
                         reported_mean_s=x[k][present].mean(), capped_s=x[k].mean(),
                         any_miss=(~present).any(1).sum(), later_report=again.any(1).sum(),
                         E2=(e[k]==2).sum(), E2_reported=retry.sum(),
                         E2_once_or_more=retry.any(1).sum(), E2_twice_or_more=(retry.sum(1)>=2).sum()))
    d, c = rows
    md, mc = [r['missed']/r['targets'] for r in rows]
    a, b = [r['reported_mean_s'] for r in rows]
    return rows, dict(timing=timing, gap_s=d['capped_s']-c['capped_s'],
                      omission_s=(md-mc)*(20-(a+b)/2), latency_s=(a-b)*(1-(md+mc)/2),
                      reported_gap_s=a-b, reported_p=(abs(diff)>=abs(a-b)-1e-9).mean())


def analyze(data, out, trials, scores):
    w = np.stack([r['wait'] for r in trials])
    e = np.array([r['omissions'] for r in trials])
    eda = np.stack([r['eda'] for r in trials])
    metrics = np.c_[w[:, 2], eda]
    notes = read(data/'oral_annotations.tsv')
    noted = {r['participant_id'] for r in notes if r['annotation']=='merge_not_credited'}
    lex = {q['word']:q for q in read(data/'lexicon.tsv')}
    tab1, app, oral, ed, association, descriptives, counts = [], [], [], [], [], [], []
    for j in range(1,6):
        pairs = {}
        for group in ('D','C'):
            seq = [r for r in trials if r['run']==j and r['group']==group]
            pairs[group] = ' '.join(t+('*' if group=='D' and k<2 and
                lex[t]['no_alternative_in_index']=='*' else '') for k,t in enumerate(seq[0]['words']))
            if group=='D':
                for k, word in enumerate(seq[0]['words'][:2]):
                    app.append(dict(**lex[word], no_press_D=sum(r['wait'][k]==20 for r in seq)))
        tab1.append(dict(run=j, **pairs))
    save(out/'table1.tsv',tab1)
    save(out/'tableA1.tsv',app)
    for h in (3,5):
        ids, I, g = panel(trials,h)
        x = w[I,2]
        gaps = x[g].mean(0)-x[~g].mean(0)
        M = assignments(g)
        perm = (M/g.sum()-(1-M)/(~g).sum()) @ x
        p = (abs(perm)>=abs(gaps)-1e-9).mean(0)
        targets = []
        for j in range(h):
            keep = np.arange(len(g))
            loo = [x[g & (keep!=k),j].mean()-x[(~g) & (keep!=k),j].mean() for k in keep]
            row = dict(run=j+1, target_D=trials[I[g,j][0]]['words'][2],
                       target_C=trials[I[~g,j][0]]['words'][2], gap=gaps[j],
                       **ci(x[:,j],g), loo_min=min(loo), loo_max=max(loo))
            if h==3:
                row.update(p=p[j], holm3=holm(p)[j])
            for label, k in [('D',g),('C',~g)]:
                a = x[k,j]
                row.update({label:a.mean(), 'no_'+label:(a==20).sum(),
                            'reported_'+label:a[a<20].mean()})
            targets.append(row)
        save(out/('table2.tsv' if h==3 else 'table3.tsv'),targets)
        for label, k in [('D', g), ('C', ~g)]:
            initial = w[I[k], :2]
            counts.append(dict(runs=h,group=label,preceding_words=initial.size,
                unanswered=(initial==20).sum(),mean_wait_s=initial.mean(),
                **{f'E{i}':(e[I[k]]==i).sum() for i in range(3)}))
        for j,row in enumerate(trajectories(metrics[I],g,OUTCOMES)):
            row.update(ci(metrics[I,j].mean(1),g))
            descriptives.append({k:v for k,v in row.items() if not k.startswith('holm_')})
        if h==3:
            v = x[:,:2].mean(1)
            save(out/'without_recent.tsv',[dict(gap=v[g].mean()-v[~g].mean(), **ci(v,g))])
            a = np.array([s in noted for s in ids])
            for label,k in [('merge',g&a),('other',g&~a)]:
                oral.append(dict(annotation=label,n=k.sum(),GARE_s=x[k,0].mean(),
                    BEAU_s=x[k,1].mean(),RECENT_presses=(x[k,2]<20).sum()))
            save(out/'germe.tsv',oral)
            save(out/'oral_counts.tsv',[dict(annotation=k,count=sum(r['annotation']==k for r in notes))
                 for k in sorted(set(r['annotation'] for r in notes))])
        else:
            late = x.copy()
            for a, b in np.ndindex(I.shape):
                q = trials[I[a,b]]['journal']
                if int(q['journal_press_count'])!=int(q['n_presses']):
                    late[a,b] = float(q['journal_first_press_s'])
            results = [reporting(arr,e[I],g,t) for arr,t in [(x,'aligned'),(late,'with_late_MONDE')]]
            save(out/'resumption.tsv',sum([r[0] for r in results],[]))
            save(out/'components.tsv',[r[1] for r in results])
        ed.extend(omission_effect(g,e[I],eda[I],OUTCOMES[1:]))
        association.extend(personality(np.stack([scores[s] for s in ids]),x.mean(1),g,h))
    for rows, name, dest in [(ed,'holm8','conductance_tests'),(association,'holm10','ocean_wait')]:
        for r, adj in zip(rows,holm([r['p'] for r in rows])):
            r[name]=adj
        save(out/(dest+'.tsv'),rows)
    save(out/'outcomes.tsv',descriptives)
    save(out/'response_history.tsv',counts)
    save(out/'conductance_levels.tsv',[dict(level='E'+str(i),n=(e==i).sum(),
        target_delta_uS=eda[e==i,0].mean(),post_delta_uS=eda[e==i,1].mean()) for i in range(3)])
    return metrics,e
