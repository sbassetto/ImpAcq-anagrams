"""Whole displays, phase estimates, regional selectivity, H3 and Table 4."""
import numpy as np
from .model import read, save, MODES, holm, trajectories, omission_effect, phase, welch
from .behavior import OUTCOMES
from .records import panel


def shifts(x, g, names, h, mode, term):
    p = welch(x,g)[0]
    delta = x[g].mean(0)-x[~g].mean(0)
    return [dict(runs=h, model=mode, term=term, region=name, D=x[g,j].mean(),
                 C=x[~g,j].mean(), gap=delta[j],p=p[j],holm_regions=z)
            for j,(name,z) in enumerate(zip(names,holm(p)))]


def fit(out, trials, names, signals, metrics, omissions, scores):
    W = np.stack([r['L'] for r in trials])
    contrasts = np.einsum('bct,btr->bcr',W,signals)
    rows = []
    for i,r in enumerate(trials):
        for j,k in enumerate(names):
            rows.append(dict(participant_id=r['pid'],run=r['run'],region=k,
                   **dict(zip(('C1','C2','C3'),contrasts[i,:,j]))))
    save(out/'run_contrasts.tsv',rows)
    phases, effects, changes, summary, diagnostic, descriptive, levels = [],[],[],[],[],[],[]
    for h in (3,5):
        ids,I,g = panel(trials,h)
        c1 = contrasts[I,0]
        combined = np.concatenate([c1,metrics[I]],axis=2)
        keys = names+OUTCOMES
        summary.extend(trajectories(c1,g,names))
        save(out/f'multimodal_{h}.tsv',trajectories(combined,g,keys))
        effects.extend(omission_effect(g,omissions[I],combined,keys))
        for lvl in range(3):
            a = combined[omissions[I]==lvl]
            for name,mean in zip(keys,a.mean(0)):
                levels.append(dict(runs=h,level=lvl,n=len(a),outcome=name,mean=mean))
        z = np.column_stack((np.stack([scores[s] for s in ids]),combined.mean(1)))
        for subset in (g,~g):
            z[subset] -= z[subset].mean(0)
        cor = np.corrcoef(z.T)[:5,5:]
        for t,trait in enumerate('OCEAN'):
            for j,name in enumerate(keys):
                descriptive.append(dict(runs=h,trait=trait,outcome=name,r=cor[t,j]))
        all_modes = []
        for mode in ('whole',)+MODES:
            if mode=='whole':
                pre = c1
            else:
                estimates = [phase([trials[i] for i in ix],signals[ix],mode) for ix in I]
                pre, beta = (np.stack([a[k] for a in estimates]) for k in (0,1))
                diagnostic.append(dict(runs=h,model=mode,people=len(I),total_runs=I.size,
                    full_rank_runs=sum(a[2] for a in estimates),max_weight_share=max(a[3] for a in estimates)))
                terms = ('pair_shift','target_shift','motor') if mode=='split' else ('shift','motor')
                for j in range(beta.shape[1]):
                    phases.extend(shifts(beta[:,j],g,names,h,mode,terms[j]))
                if mode in ('standard','run_motor'):
                    changes.extend(shifts((pre-c1).mean(1),g,names,h,mode,'pre_minus_whole_C1'))
            all_modes.extend(dict(model=mode,**r) for r in trajectories(pre,g,names))
        for question in ('mean','slope','profile'):
            for r,p in zip(all_modes,holm([q['p_'+question] for q in all_modes])):
                r['holm_models_'+question]=p
        save(out/f'models_{h}.tsv',all_modes)
        if len(names)==16:
            mean = c1.mean(2,keepdims=True)
            rel = (c1-mean)*len(names)/(len(names)-1)
            save(out/f'relative_{h}.tsv',trajectories(np.concatenate([rel,mean],2),g,names+['ROI_mean']))
    for group in (effects,phases):
        for r,p in zip(group,holm([a['p'] for a in group])):
            r['holm_family']=p
    for name,records in [('phases',phases),('model_change',changes),('omission_tests',effects),
                 ('regional',summary),('phase_support',diagnostic),('ocean_descriptive',descriptive),
                 ('levels',levels)]:
        save(out/(name+'.tsv'),records)


def tables(data,out):
    pre = {r['outcome']:r for r in read(out/'MNI/models_5.tsv') if r['model']=='standard'}
    shift = {r['region']:r for r in read(out/'MNI/phases.tsv') if
             (r['runs'],r['model'],r['term'])==('5','standard','shift')}
    rows = []
    for r in read(out/'coverage.tsv'):
        k=r['region']
        rows.append(dict(**r,pre_C1=pre[k]['gap'],shift=shift[k]['gap'],
                         p=shift[k]['p'],holm16=shift[k]['holm_regions']))
    save(out/'table4.tsv',rows)
    old = {(r['space'],r['runs'],r['region']):float(r['difference'])
           for r in read(data/'pre_topup_means.tsv')}
    rows = []
    for space in ('native','MNI'):
        for q in read(out/space/'regional.tsv'):
            a,b = old[space,q['runs'],q['outcome']],float(q['gap'])
            rows.append(dict(space=space,runs=q['runs'],region=q['outcome'],
                             before=a,after=b,same_sign=int(a*b>0)))
    save(out/'regional_signs.tsv',rows)
