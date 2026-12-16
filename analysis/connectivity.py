"""Residual correlations, participant means on Fisher's scale and joint pair tests."""
from itertools import combinations
import numpy as np
from .model import holm, read, save, welch
from .records import panel


def analyze(data,out,trials,names,y,rest):
    rows,overall = [],[]
    old = {(r['runs'],r['A'],r['B']):float(r['difference']) for r in read(data/'pre_topup_edges.tsv')}
    for model,key in [('residual','full'),('motion_drift','base')]:
        z = []
        for r,Y in zip(trials,y):
            X = r[key]
            residual = Y - X @ np.linalg.lstsq(X,Y,rcond=None)[0]
            z.append(np.arctanh(np.corrcoef(residual.T)[np.triu_indices(len(names),1)]))
        for h in (3,5):
            _,I,g = panel(trials,h)
            subject = np.stack(z)[I].mean(1)
            _,t,i = welch(subject,g)
            score = (t*t).sum(1)
            p = (abs(t)>=abs(t[i])-1e-10).mean(0)
            overall.append(dict(runs=h,model=model,n=len(g),permutations=len(t),
                          sum_t2=score[i],p=(score>=score[i]-1e-9).mean()))
            D,C=subject[g].mean(0),subject[~g].mean(0)
            for j,((a,b),adj) in enumerate(zip(combinations(names,2),holm(p))):
                row = dict(runs=h,model=model,A=a,B=b,z_D=D[j],z_C=C[j],
                           delta_z=D[j]-C[j],p=p[j],holm66=adj)
                if model=='residual':
                    before=old[str(h),a,b]
                    row.update(before=before,same_sign=int(before*row['delta_z']>0))
                rows.append(row)
    for records,k in [(rows,'holm264'),(overall,'holm4')]:
        for row,v in zip(records,holm([r['p'] for r in records])):
            row[k]=v
    save(out/'task_pairs.tsv',rows)
    save(out/'task_global.tsv',overall)
    keep=['DRN','vmPFC_FMC','PCC','Left_Accumbens','Right_Accumbens']
    g=np.array([group=='D' for group,_,_ in rest])
    z=[]
    for _,Y,motion in rest:
        X=np.column_stack([np.ones(len(Y)),np.linspace(-1,1,len(Y)),motion])
        y5=Y[:,[names.index(k) for k in keep]]
        res=y5-X@(np.linalg.pinv(X)@y5)
        norm=res/np.linalg.norm(res,axis=0)
        z.append(np.arctanh((norm.T@norm)[np.triu_indices(5,1)]))
    z=np.stack(z)
    p=welch(z,g)[0]
    save(out/'rest_pairs.tsv',[dict(A=a,B=b,delta_z=delta,p=prob,holm10=adj) for
        (a,b),delta,prob,adj in zip(combinations(keep,2),z[g].mean(0)-z[~g].mean(0),p,holm(p))])
