import numpy as np, json
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, brier_score_loss, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.calibration import CalibratedClassifierCV
rng = np.random.default_rng(42)
FS=20; T=60; t=np.arange(T)/FS

# ---------- Part A: impact detection on de-identified height trajectories ----------
def sig(h0,h1,t0,dur,shape):
    x=np.clip((t-t0)/dur,0,1)
    if shape=='fall': x=x**2.2   # accelerating descent
    else: x=0.5-0.5*np.cos(np.pi*x)  # smooth
    return h0+(h1-h0)*x
def gen(cls,noise):
    h0=rng.uniform(1.4,1.75); t0=rng.uniform(0.5,1.6)
    if cls==1:  # fall
        dur=rng.uniform(0.35,0.8); h1=rng.uniform(0.1,0.35); h=sig(h0,h1,t0,dur,'fall')
        # impact rebound + stillness
        h=h+ (t>t0+dur)*0.04*np.exp(-(t-t0-dur)*8)*np.sin(40*(t-t0-dur))
    else:
        k=rng.integers(0,5)
        if k==0: h=sig(h0,rng.uniform(0.85,1.05),t0,rng.uniform(0.9,2.0),'s')    # sit down
        elif k==1: h=sig(h0,rng.uniform(0.15,0.4),t0,rng.uniform(1.2,2.4),'s')   # controlled lie down
        elif k==2: # bend / pick-up then recover
            h=sig(h0,rng.uniform(0.5,0.8),t0,rng.uniform(0.5,1.0),'s'); h=h+ (t>t0+1.2)*(h0-h)*np.clip((t-t0-1.2)/0.8,0,1)
        elif k==3: # fast sit-drop (plop into chair) - hard negative
            h=sig(h0,rng.uniform(0.8,1.0),t0,rng.uniform(0.3,0.6),'fall')
        else: h=h0+0.03*np.sin(2*np.pi*rng.uniform(1.5,2.2)*t)  # walking bob
    h=h+rng.normal(0,noise,T)
    drop=rng.random(T)<0.05; h[drop]=np.nan  # occlusion / radar dropout
    s=np.isnan(h); h=np.interp(t,t[~s],h[~s])
    return h
def feats(h):
    v=np.gradient(h,1/FS); a=np.gradient(v,1/FS)
    hs=np.convolve(h,np.ones(3)/3,'same'); vs=np.gradient(hs,1/FS)
    i=np.argmin(vs)
    return [vs.min(), np.abs(a).max(), h[:10].mean()-h[-10:].mean(), h[-10:].mean(), h[-10:].std(),
            (hs[:i]-hs[min(i+10,T-1)]).max() if i>0 else 0, np.sum(vs<-0.8)/FS, h.min()]
def baseline(F): return ((F[:,0]<-1.0)&(F[:,3]<0.5)).astype(int)
def run_A(noise,n=1500):
    y=np.r_[np.ones(n//3),np.zeros(n-n//3)].astype(int)
    X=np.array([feats(gen(c,noise)) for c in y])
    skf=StratifiedKFold(5,shuffle=True,random_state=0); pb=np.zeros(n,int); pm=np.zeros(n,int)
    for tr,te in skf.split(X,y):
        m=GradientBoostingClassifier(random_state=0).fit(X[tr],y[tr]); pm[te]=m.predict(X[te]); pb[te]=baseline(X[te])
    neg=(y==0)
    r={}
    for nm,p in [('thr',pb),('gbm',pm)]:
        r[nm]=dict(P=precision_score(y,p),R=recall_score(y,p),F1=f1_score(y,p),FPR=p[neg].mean())
    return r
A={}
for s in [0.02,0.05,0.10]:
    A[s]=run_A(s); print('A',s,{k:{a:round(b,3) for a,b in v.items()} for k,v in A[s].items()})

# ---------- Part B: pre-fall frailty forecasting from 12-week longitudinal trajectories ----------
W=12
def gen_person():
    f0=rng.beta(2,4); slope=rng.normal(0.004,0.012)*(1+2*f0)  # latent frailty and drift
    ab=rng.random()<0.25; # abrupt decline subgroup (prodromal)
    jump=rng.uniform(0.05,0.25) if ab else 0; jw=rng.integers(6,11)
    fr=np.array([f0+slope*w+(jump if w>=jw else 0) for w in range(W)])
    gait=1.25-0.7*fr+rng.normal(0,0.05,W)
    night=1.0+6*fr+rng.normal(0,0.8,W)
    active=7.0-5*fr+rng.normal(0,0.6,W)
    sway=0.02+0.09*fr+rng.normal(0,0.01,W)
    base=rng.normal(0,0.04) # between-person offset in gait baseline
    gait=gait+base
    # 30-day fall hazard from CURRENT latent state + recent deterioration + nuisance
    cur=fr[-1]; det=fr[-1]-fr[:4].mean()
    logit=-5.2+7.0*cur+9.0*det+rng.normal(0,0.6)
    y=rng.random()<1/(1+np.exp(-logit))
    return np.c_[gait,night,active,sway],y
def f_static(M): return M[-2:].mean(0)
def f_traj(M):
    w=np.arange(W); sl=[np.polyfit(w,M[:,j],1)[0] for j in range(M.shape[1])]
    return np.r_[M[-2:].mean(0), sl, M[-4:].mean(0)-M[:4].mean(0), M.std(0)]
N=3000; D=[gen_person() for _ in range(N)]; y=np.array([d[1] for d in D]).astype(int)
print('prevalence',y.mean())
Xs=np.array([f_static(d[0]) for d in D]); Xt=np.array([f_traj(d[0]) for d in D])
skf=StratifiedKFold(5,shuffle=True,random_state=1)
def cv(X,mk,cal=False):
    p=np.zeros(N)
    for tr,te in skf.split(X,y):
        m=mk().fit(X[tr],y[tr]); p[te]=m.predict_proba(X[te])[:,1]
    return p
lr=lambda: make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000))
gb=lambda: GradientBoostingClassifier(random_state=0,n_estimators=150,max_depth=2)
models={'Static snapshot (LR)':cv(Xs,lr),'Trajectory features (LR)':cv(Xt,lr),'Trajectory features (GBM)':cv(Xt,gb)}
B={}
for k,p in models.items():
    B[k]=dict(AUC=roc_auc_score(y,p),Brier=brier_score_loss(y,p)); print('B',k,{a:round(b,3) for a,b in B[k].items()})
# bootstrap CI for AUC gap
ps,pt=models['Static snapshot (LR)'],models['Trajectory features (LR)']
gaps=[]
for _ in range(500):
    i=rng.integers(0,N,N)
    if y[i].sum()<5: continue
    gaps.append(roc_auc_score(y[i],pt[i])-roc_auc_score(y[i],ps[i]))
print('AUC gap CI',np.percentile(gaps,[2.5,97.5]),np.mean(gaps))
# lead-time-style: sensitivity at top-20% risk
for k,p in models.items():
    th=np.quantile(p,0.8); print(k,'sens@top20%',round(((p>=th)&(y==1)).sum()/y.sum(),3))
# plots
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import os; os.makedirs('figures', exist_ok=True)
plt.rcParams.update({'font.size':8,'font.family':'serif'})
fig,ax=plt.subplots(figsize=(3.3,2.6))
for k,p in models.items():
    fpr,tpr,_=roc_curve(y,p); ax.plot(fpr,tpr,label=f"{k.split(' (')[0]} {k.split('(')[1][:-1]} (AUC {B[k]['AUC']:.2f})")
ax.plot([0,1],[0,1],'k:',lw=.8); ax.set_xlabel('False positive rate'); ax.set_ylabel('True positive rate'); ax.legend(fontsize=6,loc='lower right'); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig('roc.pdf'); plt.savefig('figures/roc.png', dpi=200)
fig,ax=plt.subplots(figsize=(3.3,2.4)); xs=np.arange(3); w=.35
ax.bar(xs-w/2,[A[s]['thr']['F1'] for s in A],w,label='Threshold rule'); ax.bar(xs+w/2,[A[s]['gbm']['F1'] for s in A],w,label='Feature-based GBM')
ax.set_xticks(xs); ax.set_xticklabels([f'{s:.2f}' for s in A]); ax.set_xlabel('Sensing noise $\\sigma$ (m)'); ax.set_ylabel('F1 (fall class)'); ax.set_ylim(0,1.05); ax.legend(fontsize=6,loc='lower left'); ax.grid(alpha=.3,axis='y')
plt.tight_layout(); plt.savefig('noise.pdf'); plt.savefig('figures/noise.png', dpi=200)
json.dump({'A':{str(k):v for k,v in A.items()},'B':B,'prev':float(y.mean())},open('res.json','w'),indent=1)
