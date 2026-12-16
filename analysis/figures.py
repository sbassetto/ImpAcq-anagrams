"""English plots from the current computations and the archived anatomy display."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from .model import read

INK, TEAL, RUST = '#14324c','#007669','#b7491b'
GRID = '#dbe5ec'
GROUPS = [('D',RUST,'o','Difficult'), ('C',TEAL,'s','Comparison')]


def finish(fig,out,n):
    fig.savefig(out/f'Figure{n}.png',dpi=280,bbox_inches='tight',pad_inches=.15)
    plt.close(fig)


def targets(out):
    rows = read(out/'table2.tsv')
    names = [q['target_D'] for q in rows]
    fig,(a,b) = plt.subplots(1,2,figsize=(8.8,3.4),layout='constrained')
    x = np.arange(3)
    for (group,c,m,label),dx in zip(GROUPS,(-.09,.09)):
        y=[float(q[group]) for q in rows]
        a.scatter(x+dx,y,color=c,marker=m,s=48,label=label)
        for i,v in enumerate(y):
            a.text(i+dx,v+1.1,f'{v:.1f}',ha='center',color=c,weight='bold',size=9)
    a.set(xticks=x,xticklabels=names,xlim=(-.48,2.48),ylim=(0,20),yticks=range(0,21,5))
    a.grid(axis='y',color=GRID)
    a.legend(loc='upper center',bbox_to_anchor=(.5,-.1),ncol=2,frameon=False)
    b.axvline(0,ls='--',color='#748896',lw=1)
    for i,q in enumerate(rows):
        b.hlines(i,float(q['low95']),float(q['high95']),color=INK,lw=2)
        b.scatter(float(q['gap']),i,color=INK,marker='D',s=42)
    b.set(yticks=x,yticklabels=names,ylim=(2.5,-.5),xlim=(-13,20),xlabel='Difficult minus comparison')
    b.grid(axis='x',color=GRID)
    a.set_title('A    Capped wait (s)',loc='left')
    b.set_title('B    Difference and 95% CI (s)',loc='left')
    finish(fig,out,3)


def anatomy(data,out):
    fig=plt.figure(figsize=(10,7.7))
    fig.text(.01,.97,'A    Mean T1-weighted anatomy',weight='bold',size=15)
    fig.text(.99,.97,'13 participants   /   MNI152   /   2 mm',ha='right',size=11)
    with np.load(data/'mean_t1_planes.npz',allow_pickle=False) as arc:
        for i,(label,left,right) in enumerate([('Sagittal   x = 0 mm','A','P'),
            ('Coronal   y = +12 mm','L','R'),('Axial   z = −8 mm','L','R')]):
            a=fig.add_axes([.01+.33*i,.545,.32,.338])
            bg=arc[f'gray{i}']
            a.imshow(bg,cmap='gray',vmin=0,vmax=255,interpolation='bilinear')
            a.set_title(label,size=11)
            a.set_facecolor('black')
            h,w=bg.shape
            a.set(xlim=(w/2-59,w/2+59),ylim=(h/2+47,h/2-48),xticks=[],yticks=[])
            for x,s in [(.05,left),(.95,right)]:
                a.text(x,.48,s,transform=a.transAxes,color='white',ha='center',weight='bold')
    fig.text(.01,.466,'B    Shared coverage after distortion correction',weight='bold',size=15)
    fig.text(.99,.466,'64 runs   /   13 participants',ha='right',size=11)
    rows=read(out/'coverage.tsv')
    for k,idx in enumerate([[1,0,2,3,5,4,14,15],[8,9,6,7,10,11,12,13]]):
        ax=fig.add_axes([.185+.5*k,.016,.30,.412])
        ax.set(xlim=(0,128),ylim=(7.5,-.5))
        for j,i in enumerate(idx):
            v=float(rows[i]['percent'])
            name=rows[i]['label'].replace('inferior frontal, ','IFG ')
            ax.barh(j,100,color=GRID,height=.52)
            ax.barh(j,v,color=TEAL,height=.52)
            ax.text(-4,j,name,ha='right',va='center')
            ax.text(126,j,f'{v:.1f}%',ha='right',va='center')
        ax.axis('off')
    finish(fig,out,2)


def curves(out):
    fig,axs=plt.subplots(1,2,figsize=(10,4.7))
    fig.subplots_adjust(top=.76,bottom=.19,left=.085,right=.97,wspace=.18)
    for i,(k,lab) in enumerate([('PCC','A    Posterior cingulate'),('Right_Accumbens','B    Right nucleus accumbens')]):
        row=next(v for v in read(out/'MNI/regional.tsv') if v['runs']=='5' and v['outcome']==k)
        a=axs[i]
        a.axvspan(3.5,5.42,color='#eef3f5')
        a.set(xlim=(.58,5.42),ylim=(-1.6,2.08))
        a.grid(axis='y',color=GRID)
        a.axhline(0,color='#668394',lw=1)
        for group,c,m,label in GROUPS:
            a.plot(range(1,6),[float(row[f'{group}_{j}']) for j in range(1,6)],
                   color=c,marker=m,lw=2.3,ms=7,label=label)
        a.set_xticks(range(1,6),['GARE','BEAU','RECENT','4','5'])
        a.set_title(lab,loc='left',pad=11)
    axs[0].set_ylabel('C1  (BOLD percentage points)')
    fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False)
    fig.text(.51,.035,'Runs 1–3 share the same targets. Shading marks different targets in runs 4 and 5.',ha='center')
    finish(fig,out,4)


def networks(out):
    keys='DRN vmPFC_FMC PCC ACC insula subcallosal Left_Amygdala Right_Amygdala Left_Accumbens Right_Accumbens Left_Caudate Right_Caudate'.split()
    labels='DRN FMC PCC ACC Ins Sub AmL AmR AcL AcR CaL CaR'.split()
    cmap=LinearSegmentedColormap.from_list('dc',['#0c5384','#75baca','#f7f8f6','#efb97f','#9c360c'])
    mat=np.full((12,12),np.nan)
    for r in read(out/'task_pairs.tsv'):
        if r['model']=='residual':
            i,j=sorted([keys.index(r[q]) for q in ('A','B')])
            if r['runs']=='5':
                i,j=j,i
            mat[i,j]=float(r['delta_z'])
    fig=plt.figure(figsize=(10,4.65))
    a=fig.add_axes([.06,.10,.41,.78])
    b=fig.add_axes([.71,.17,.25,.65])
    im=a.imshow(mat,vmin=-.4,vmax=.4,cmap=cmap)
    a.set_xticks(np.arange(12),labels,fontsize=9)
    a.set_yticks(np.arange(12),labels,fontsize=9)
    a.set_facecolor('#cbd2dc')
    fig.text(.04,.95,'A    During anagrams',weight='bold',size=12)
    fig.text(.04,.9,'Above diagonal, 3 runs      /      Below, 5 runs')
    fig.text(.56,.95,'B    Post-task rest',weight='bold',size=12)
    fig.text(.56,.9,'10 pairs in 13 participants')
    fig.colorbar(im,cax=fig.add_axes([.478,.2,.012,.59]),ticks=[-.4,-.2,0,.2,.4])
    b.set(ylim=(9.5,-.5),xlim=(-.21,.21),xlabel='Δ Fisher z  (D − C)')
    b.axvline(0,color=INK,lw=1)
    rest=read(out/'rest_pairs.tsv')
    for i,r in enumerate(rest):
        v=float(r['delta_z'])
        b.hlines(i,0,v,color=cmap((v+.4)/.8),lw=3)
        b.plot(v,i,'o',color=RUST if v>=0 else TEAL,ms=5)
    b.set_yticks(range(10),[' – '.join(labels[keys.index(r[u])] for u in ('A','B')) for r in rest],fontsize=10)
    b.grid(axis='x',color=GRID)
    finish(fig,out,5)


def draw(data,out,tables,projected=False):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':INK,
        'axes.labelcolor':INK,'axes.titlecolor':INK,'axes.titleweight':'bold','axes.axisbelow':True,
        'xtick.color':INK,'ytick.color':INK,'xtick.major.size':0,'ytick.major.size':0,
        **{'axes.spines.'+k:False for k in ['left','right','top','bottom']}})
    targets(out)
    if not tables:
        anatomy(out if projected else data,out)
        curves(out)
        networks(out)
