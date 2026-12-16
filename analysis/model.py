"""Participant-level randomization, double gamma design and pooled phase estimates."""
import csv
import math
from itertools import combinations, permutations
import numpy as np

TR = 2.89
T = (np.arange(22) + .5) * TR
CONTRAST = np.array([[-.5, -.5, 1], [1., -1, 0], [0., -1, 1]])
MODES = ('standard', 'first_only', 'run_motor', 'early', 'late',
         'short_hrf', 'long_hrf', 'split')


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def save(path, rows):
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        out = csv.DictWriter(f, fieldnames=fields, delimiter='\t', lineterminator='\n')
        out.writeheader()
        out.writerows(rows)


def holm(p):
    order = np.argsort(p)
    ranked = np.asarray(p)[order] * np.arange(len(p), 0, -1)
    return np.minimum(1, np.maximum.accumulate(ranked))[np.argsort(order)]


def assignments(g):
    ix = np.array(list(combinations(range(len(g)), int(g.sum()))))
    M = np.zeros((len(ix), len(g)))
    M[np.arange(len(M))[:, None], ix] = 1
    return M


def welch(y, g):
    """One column per outcome. Reassign participants jointly across columns."""
    y = np.asarray(y, float).reshape(len(g), -1)
    M = assignments(g)
    def stats(m):
        n = m.sum(1)[:, None]
        u = m @ y / n
        return u, (m @ (y*y) - n*u*u) / (n*(n-1))
    a, va = stats(M)
    b, vb = stats(1-M)
    t = (a-b) / np.sqrt(np.maximum(va+vb, 1e-24))
    i = np.flatnonzero((M == g).all(1)).item()
    p = (abs(t) >= abs(t[i]) - 1e-9).mean(0)
    return p, t, i


def trajectories(x, g, names):
    """People × runs × outcomes. Each question has its own Holm family."""
    n, h, k = x.shape
    idx = np.arange(h) - (h-1)/2
    slope = np.einsum('ijk,j->ik', x, idx/(idx@idx))
    M = assignments(g)
    gap = (M/g.sum() - (1-M)/(~g).sum()) @ (x-x.mean(1, keepdims=True)).reshape(n, -1)
    profiles = np.sum(gap.reshape(-1, h, k)**2, axis=1)
    stat = profiles[np.flatnonzero((M == g).all(1)).item()]
    tests = {'mean': welch(x.mean(1), g)[0], 'slope': welch(slope, g)[0],
             'profile': (profiles >= stat-1e-9).mean(0)}
    joint = holm(np.concatenate(list(tests.values()))).reshape(3, k)
    rows = []
    for j, name in enumerate(names):
        d, c = x[g, :, j].mean(0), x[~g, :, j].mean(0)
        sd, sc = slope[g, j].mean(), slope[~g, j].mean()
        row = dict(runs=h, outcome=name, n_D=g.sum(), n_C=(~g).sum(),
                   D=d.mean(), C=c.mean(), gap=(d-c).mean(), slope_D=sd,
                   slope_C=sc, slope_gap=sd-sc, profile_stat=stat[j])
        for i, (key, p) in enumerate(tests.items()):
            row['p_'+key] = p[j]
            row['holm_'+key] = holm(p)[j]
            row['holm_joint_'+key] = joint[i, j]
        for i in range(h):
            row[f'D_{i+1}'], row[f'C_{i+1}'] = d[i], c[i]
        rows.append(row)
    return rows


def omission_effect(g, e, y, keys):
    """Exchange participant histories within list after removing person and run means."""
    z = np.stack([e, e == 1, e == 2], axis=2).astype(float)
    sx = np.zeros((3, 3))
    parts = []
    for subset in (g, ~g):
        def center(x):
            a = x[subset].copy()
            a -= a.mean(1, keepdims=True)
            return a - a.mean(0, keepdims=True)
        a, b = center(z), center(y)
        ix = np.array(list(permutations(range(len(a)))))
        parts.append(np.einsum('ijk,aijh->akh', a, b[ix]))
        sx += np.einsum('ijk,ijl->kl', a, a)
    a, b = parts
    inv = np.linalg.inv(sx[1:, 1:])
    rows = []
    for j, key in enumerate(keys):
        v = a[0, :, j] + b[0, :, j]
        beta = inv @ v[1:]
        cutoff = v[1:] @ beta
        counts = np.zeros(2, dtype=int)
        for start in range(0, len(a), 175):
            u = a[start:start+175, None, :, j] + b[None, :, :, j]
            counts[0] += (abs(u[:, :, 0]) >= abs(v[0])-1e-10).sum()
            score = (inv[0,0]*u[:,:,1]**2 + 2*inv[0,1]*u[:,:,1]*u[:,:,2]
                     + inv[1,1]*u[:,:,2]**2)
            counts[1] += (score >= cutoff-1e-10).sum()
        for i, name in enumerate(('slope', 'global')):
            rows.append(dict(runs=e.shape[1], outcome=key, test=name,
                             slope=v[0]/sx[0,0], E1_E0=beta[0], E2_E0=beta[1],
                             permutations=len(a)*len(b), extreme=counts[i],
                             p=counts[i]/(len(a)*len(b))))
    return rows


def hrf(t, scale=1.):
    x = np.maximum(t/scale, 0)
    return 1.2*np.exp(-x)*(x**5/120-x**15/(6*math.factorial(15)))/scale


def design(run, mode):
    shift = {'early': -.5, 'late': .5}.get(mode, 0.)
    scale = {'short_hrf': .8, 'long_hrf': 1.2}.get(mode, 1.)
    def epoch(start, length):
        if length <= 0:
            return np.zeros(len(T))
        n = math.ceil(length/.05)
        step = length/n
        return hrf(T[:, None]-start-(np.arange(n)+.5)*step, scale).sum(1)*step
    starts = run['onset'] + 20*np.arange(3)
    presses = run['presses']
    events = np.concatenate([b[:1] if mode == 'first_only' else b for b in presses])
    motor = hrf(T[:, None]-events, scale).sum(1)
    words = np.stack([epoch(s+shift, 20) for s in starts], axis=1)
    after = words.copy()
    for j, (s, b) in enumerate(zip(starts, presses)):
        if not len(b) or b[0] >= T[-1]:
            after[:, j] = 0
        else:
            after[:, j] -= epoch(s+shift, min(20, max(0, b[0]-s-shift)))
    X = np.column_stack([words, run['base']])
    if mode == 'split':
        shared = np.c_[after[:, :2].sum(1), after[:, 2], motor]
    elif mode == 'run_motor':
        if motor.max() > 1e-6:
            X = np.c_[X, motor]
        shared = after.sum(1, keepdims=True)
    else:
        shared = np.c_[after.sum(1), motor]
    return X, shared


def phase(runs, y, mode):
    """Partial out the run-specific regressors before fitting participant-level terms."""
    A, Z, loadings, c1, ranks = [], [], [], [], []
    for r, arr in zip(runs, y):
        X, shared = design(r, mode)
        inv = np.linalg.pinv(X)
        l = CONTRAST[0] @ inv[:3]
        residual = np.eye(22) - X @ inv
        A.append(residual @ shared)
        Z.append(residual @ arr)
        loadings.append(l @ shared)
        c1.append(l @ arr)
        ranks.append(np.linalg.matrix_rank(A[-1]))
    A = np.vstack(A)
    if np.linalg.matrix_rank(A) < A.shape[1]:
        raise ValueError(f'Rank deficient pooled design for {mode}')
    inv = np.linalg.pinv(A)
    co = inv @ np.vstack(Z)
    pre = np.stack(c1) - np.stack(loadings) @ co
    share = (inv[0].reshape(len(runs), 22)**2).sum(1)/(inv[0] @ inv[0])
    return pre, co, sum(k == A.shape[1] for k in ranks), share.max()
