"""Regional extraction on released grids. Never estimate motion or TOPUP twice."""
from pathlib import Path
import os
import subprocess
import tempfile
import numpy as np
import nibabel as nb
from .model import read, save


def fsl_grid(im):
    a = np.diag([*im.header.get_zooms()[:3], 1.]).astype(float)
    if np.linalg.det(im.affine[:3,:3]) > 0:
        a[0,0] *= -1
        a[0,3] = -(im.shape[0]-1)*a[0,0]
    return a


def sample_native(data, person, scan, xf, names):
    im = nb.load(data/scan['bold'])
    ref = nb.load(data/person['T1w'])
    # FLIRT matrices use scaled voxel coordinates with a possible left-right flip.
    R = np.linalg.inv(fsl_grid(im)) @ np.linalg.inv(np.loadtxt(data/scan['epi_t1'])) @ fsl_grid(ref)
    arr = im.get_fdata(dtype=np.float32, caching='unchanged')
    series = []
    with np.load(data/xf['points'], allow_pickle=False) as pts:
        for name in names:
            q = np.floor(nb.affines.apply_affine(R, pts[name])+.5).astype(int)
            inside = ((q >= 0) & (q < np.array(arr.shape[:3]))).all(1)
            idx = np.unique(np.ravel_multi_index(q[inside].T, arr.shape[:3]))
            if not len(idx):
                raise ValueError('Empty native region '+name)
            series.append(arr.reshape(-1, arr.shape[3])[idx].mean(0, dtype=float))
    y = np.column_stack(series)
    mean = y.mean(0)
    if not np.isfinite(y).all() or np.any(mean<=0):
        raise ValueError('Cannot scale native signals in '+scan['bold'])
    return 100*((y-mean)/mean), im, arr, R


def project(data, person, scan, xf, im, arr, R, support):
    """Optional re-extraction at fixed common MNI coordinates, one plane stack at a time."""
    fsl = Path(os.environ['FSLDIR'])
    src = fsl/'data/standard/MNI152_T1_2mm.nii.gz'
    mask = np.asarray(nb.load(data/person['brain_mask']).dataobj)>0
    q = np.indices(arr.shape[:3]).reshape(3,-1).T
    ijk = np.floor(nb.affines.apply_affine(np.linalg.inv(R),q)+.5).astype(int)
    valid = ((ijk>=0) & (ijk<mask.shape)).all(1)
    valid[valid] = mask[tuple(ijk[valid].T)]
    y = arr.reshape(-1,22)
    mu = y.mean(1,dtype=float)
    valid &= (mu>.2*np.median(mu[valid])) & (y.std(1)>0)
    stack = np.zeros((len(valid),23),np.float32)
    stack[valid,0] = 1
    stack[valid,1:] = 100*(y[valid]/mu[valid,None]-1)
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        def warp(vol):
            image = nb.Nifti1Image(vol, im.affine)
            image.header.set_xyzt_units('mm')
            nb.save(image,td/'native.nii.gz')
            subprocess.run([str(fsl/'bin/applywarp'),'--in=native.nii.gz','--ref='+str(src),
                '--out=mni.nii.gz','--premat='+str(data/scan['epi_t1']),
                '--warp='+str(data/xf['coefficients']),'--interp=trilinear','--datatype=float'],
                cwd=td,check=True,env=dict(os.environ,FSLOUTPUTTYPE='NIFTI_GZ'))
            a = np.array(nb.load(td/'mni.nii.gz').dataobj)
            (td/'mni.nii.gz').unlink()
            return a.ravel()
        layers = np.stack([warp(a.reshape(arr.shape[:3])) for a in stack.T],axis=1)
    signals = []
    for name, idx in support.items():
        block = layers[idx]
        if not (block[:,0]>.999).all():
            raise ValueError('Released MNI support changed in '+name)
        scaled = (block[:,1:].astype(float)/block[:,:1]).astype(np.float32)
        signals.append(scaled.mean(0,dtype=float))
    return np.column_stack(signals)


def anatomical_mean(data, out, persons, xf):
    """Regenerate the 13-person mean on the FSL MNI152 2 mm template."""
    standard = Path(os.environ['FSLDIR']) / 'data/standard'
    ref = nb.load(standard/'MNI152_T1_2mm_brain_mask.nii.gz')
    mask = np.asarray(ref.dataobj) > 0
    if mask.shape != (91,109,91):
        raise ValueError('Expected the 2 mm FSL MNI152 brain mask.')
    values = np.zeros(mask.shape)
    ids = [s for s in sorted(persons) if persons[s]['panel_3']=='1']
    for s in ids:
        src = nb.load(data/xf[s]['T1_MNI'])
        if src.shape!=mask.shape or not np.allclose(src.affine,ref.affine,rtol=0,atol=.001):
            raise ValueError('Registered T1 outside the template grid.')
        y = src.get_fdata()[mask]
        med = np.median(y)
        if not (np.isfinite(y).all() and med > 0):
            raise ValueError('Invalid T1 intensity scale.')
        values[mask] += y / med
    values /= len(ids)
    im = nb.Nifti1Image(values.astype('f4'),ref.affine)
    im.header.set_xyzt_units('mm')
    nb.save(im,out/'mean_T1w_MNI.nii.gz')
    # The 99th percentile maps to gray level 230 for display only.
    a = np.clip(230*values/np.percentile(values[mask],99),0,255).astype('u1')
    np.savez_compressed(out/'mean_t1_planes.npz',gray0=a[45,:,:].T[::-1,::-1],
                        gray1=a[:,69,:].T[::-1,::-1],gray2=a[:,:,32].T[::-1,::-1])


def extract(data, out, persons, scans, trials, use_fsl):
    regions = read(data/'atlas.tsv')
    mni = [r['region'] for r in regions]
    native = sorted(mni[:12])
    xf = {r['participant_id']:r for r in read(data/'transformations.tsv')}
    with np.load(data/'support_MNI.npz',allow_pickle=False) as arc:
        support = {k:arc[k] for k in mni}
    save(out/'coverage.tsv',[dict(**r, voxels=len(support[r['region']]),
         percent=100*len(support[r['region']])/int(r['atlas_voxels'])) for r in regions])
    if use_fsl and 'FSLDIR' not in os.environ:
        raise RuntimeError('Set FSLDIR to use --project-mni.')
    if use_fsl:
        anatomical_mean(data, out, persons, xf)
    Y, Z, rest = [], [], []
    for i,r in enumerate(trials,1):
        s, row = r['pid'],r['scan']
        y, im, arr, R = sample_native(data,persons[s],row,xf[s],native)
        Y.append(y)
        if use_fsl:
            z = project(data,persons[s],row,xf[s],im,arr,R,support)
        else:
            z = np.array([[float(v[k]) for k in mni] for v in read(data/row['signal_MNI'])])
        Z.append(z)
        if i%8==0:
            print(f'Extracted {i} of 64 task runs',flush=True)
    for row in scans:
        s = row['participant_id']
        if row['task']=='rest' and persons[s]['panel_3']=='1':
            y = sample_native(data,persons[s],row,xf[s],native)[0]
            rest.append((persons[s]['condition'],y,np.loadtxt(data/row['movement'])))
    if len(rest)!=13:
        raise ValueError('Expected 13 post-task scans in the comparison.')
    return {'native':(native,np.stack(Y)), 'MNI':(mni,np.stack(Z))},rest
