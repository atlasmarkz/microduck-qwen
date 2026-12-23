"""Synthetic check of experiments/THEORY-TEAM-DECISION.md: the improved decision rule against the best fixed threshold.

    python3 experiments/habitat/theory_sim.py        (numpy, seconds; made-up arrival rates, so only the comparison between
                                                      rows means anything, not the success rates themselves)
"""

import numpy as np
from statistics import NormalDist
N=NormalDist(); T=500; D=25   # D: steps to walk to a remembered candidate
def sample(n,rng,g,tau,lam,d):
    # goal sighted once at an exponential time (prob g), false candidates Poisson; score x: N(d,1) true, N(0,1) false
    t1=np.where(rng.random(n)<g,rng.exponential(tau,n),1e9); x1=rng.normal(d,1,n)
    M=12; tf=np.cumsum(rng.exponential(lam,(n,M)),1); xf=rng.normal(0,1,(n,M))
    t=np.concatenate([t1[:,None],tf],1); x=np.concatenate([x1[:,None],xf],1); y=np.zeros_like(t,bool); y[:,0]=True
    o=np.argsort(t,1); return [np.take_along_axis(a,o,1) for a in (t,x,y)]
def post(t,x,g,tau,lam,d):
    h1=g*np.exp(-t/tau)/tau/(1-g+g*np.exp(-t/tau)); lo=np.log(np.maximum(h1,1e-300)*lam)+d*x-d*d/2; return 1/(1+np.exp(-lo))
def run(t,x,y,p,bar,recall):
    # bar(t): accept posterior above it; recall: later, go back to the best refused candidate when it passes the falling bar
    n=len(t); done=np.zeros(n,bool); ok=np.zeros(n,bool); when=np.full(n,T,float); bp=np.zeros(n); by=np.zeros(n,bool)
    grid=np.arange(0,T-D+1,5.); B=bar(grid)
    prev=np.zeros(n)
    for j in range(t.shape[1]+1):
        now=t[:,j] if j<t.shape[1] else np.full(n,1e9)
        if recall:   # first grid time in [prev, now) at which the remembered one passes
            k=np.searchsorted(-B,-bp,side='left'); tt=np.where(k<len(grid),grid[np.minimum(k,len(grid)-1)],1e9); tt=np.maximum(tt,prev)
            go=~done&(bp>0)&(tt<now)&(tt<=T-D); done|=go; ok[go]=by[go]; when[go]=tt[go]+D
        if j==t.shape[1]: break
        a=~done&(now<T)&(p[:,j]>bar(now)); done|=a; ok[a]=y[a,j]; when[a]=now[a]
        r=~done&(now<T)&(p[:,j]>bp); bp[r]=p[r,j]; by[r]=y[r,j]; prev=np.where(done,prev,np.minimum(now,T))
    return ok,when,done
def V(ok,when):
    g=np.arange(0,T+1,5); v=np.array([ok[when>s].mean() if (when>s).sum()>200 else 0. for s in g]); return lambda s: np.interp(s,g,v)
for auc in (.66,.74,.82,.90):
    d=N.inv_cdf(auc)*2**.5; P=dict(g=.9,tau=110.,lam=150.,d=d); rng=np.random.default_rng(0)
    A=sample(60000,rng,**P); pa=post(A[0],A[1],**P); X=sample(200000,rng,**P); px=post(X[0],X[1],**P)
    # hard threshold on the raw score (as a detector confidence), tuned
    best=max((run(*A,A[1],lambda s,c=c:np.full(np.shape(s),c),False)[0].mean(),c) for c in np.arange(-3,3,.25)); c=best[1]
    sx=run(*X,X[1],lambda s:np.full(np.shape(s),c),False)
    strict=run(*X,X[1],lambda s:np.full(np.shape(s),d+.5),False)
    ok,when,_=run(*A,A[1],lambda s:np.full(np.shape(s),c),False); res=[]
    for it in range(4):
        v=V(ok,when); b=lambda s,v=v:np.maximum(v(s)/(1+v(s)),1e-3); res.append(run(*X,px,b,True)[0].mean()); ok,when,_=run(*A,pa,b,True)
    print(f"AUROC {auc}: strict {strict[0].mean():.3f} (timeout {1-strict[2].mean():.3f}) | tuned threshold {sx[0].mean():.3f} | improved, 1..4 rounds {np.round(res,3)}")
