"""Run with Python 3, numpy, scipy and matplotlib. No inputs or network needed."""
from pathlib import Path
import csv
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

here=Path(__file__).resolve().parent
mpl.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','pdf.fonttype':42,
                     'axes.spines.right':False,'axes.spines.top':False,
                     'axes.edgecolor':'#73848e','axes.labelcolor':'#183444',
                     'xtick.color':'#435464','ytick.color':'#435464'})
teal,blue,orange,purple='#007776','#225ea8','#bc4c18','#704592'
from levels import nullrow, flux

def direct(J,K,q,delta,N):
    # Independently assemble the finite CTMC, including self-events at capacity.
    J=np.array(J); K=np.array(K); d=len(J)
    A=np.zeros(((N+1)*d,)*2)
    for n in range(N+1):
        for i in range(d):
            k=n*d+i
            if n: A[k,k-d]+=n*delta[i]
            for j in range(d):
                if i!=j: A[k,n*d+j]+=K[i,j]
                for m in range(n+1,N+1):
                    A[k,m*d+j]+=J[i,j]*q**(m-n-1)*(1-q if m<N else 1)
                if n==N: A[k,n*d+j]+=J[i,j]
            A[k,k]-=A[k].sum()
    return nullrow(A).reshape((N+1,d))

sym=np.array([[-1.,1.],[1.,-1.]])
q=.7
cases={
 'independent':(np.diag([q,0.]),q*sym,q,[1.,1.]),
 'reset':(np.array([[0.,q],[0.,0.]]),np.array([[0.,0.],[q,-q]]),q,[1.,1.]),
 'cycle':(q*np.array([[0.,4.],[1.,0.]]),sym,q,[1.,1.]),
 'jordan':(q*np.array([[1.,1.],[0.,1.]]),sym,q,[1.,1.]),
 'cascade':(q*np.array([[0.,1.,0.],[0.,0.,1.],[0.,0.,0.]]),
            np.array([[0.,0.,0.],[0.,0.,0.],[1.,0.,-1.]]),q,[.8,1.,1.5]),
 'mixed':(np.array([[.4,.5],[.2,.3]]),1.7*sym,.66,[.8,1.3])}
for label,params in cases.items():
    a=direct(*params,15)
    b=flux(*params,15)*params[2]**np.arange(16)[:,None]
    assert np.max(abs(a-b))<2e-13,(label,np.max(abs(a-b)))
    print(label,'direct CTMC |difference|:',np.max(abs(a-b)))

def setup(ax):
    ax.set_xscale('log')
    ax.grid(axis='y',lw=.5,color='#dde5e8')
    ax.tick_params(which='both',direction='out',length=3)
    ax.set_axisbelow(True)

n=np.arange(1,8193)
Us={}
with (here/'topology.csv').open('w',newline='') as f:
    w=csv.writer(f); w.writerow(['case','n','P_n_div_q^n','conditional_1','conditional_2','conditional_3','adjacent_normalized_growth'])
    for label,pars in cases.items():
        U=flux(*pars,9216)
        v=flux(*pars,10240)
        diff=np.max(abs(v[n]-U[n])/(1+abs(U[n])))
        print(label,'cap comparison',diff)
        assert diff<2e-9
        Us[label]=U
        H=U.sum(axis=1)
        P=U[n]/H[n,None]
        idx=(n+1)*(H[n+1]/H[n]-1)+1
        for k in n:
            w.writerow([label,k,H[k],*P[k-1],*(['']*(3-U.shape[1])),idx[k-1]])
        print('  n=8192',P[-1],H[n[-1]],idx[-1])
        if label=='reset':
            print('  n*ready',[(k,float(k*P[k-1,0])) for k in [40,200,2000,8192]])
            assert abs(8192*P[-1,0]-q/(1-q))<.01
        if label=='cycle': assert abs(P[-1,0]-1/3)<.002
        if label=='jordan': assert abs((idx[-1]-1)*np.log(8192)-1)<.35

fig,(ax,bx)=plt.subplots(1,2,figsize=(7.3,2.85))
for a in (ax,bx):
    setup(a); a.set_xlabel('Molecule count $n$'); a.set_xlim(1,8192)
for label,c,style in [('independent',teal,'-'),('reset',orange,'--')]:
    U=Us[label]; y=U[n,0]/U[n].sum(axis=1)
    ax.plot(n,y,style,c=c,lw=2,label='Independent switch' if label=='independent' else 'Burst resets promoter')
    if label=='reset': bx.plot(n,n*y,c=c,lw=2,label='Reset model')
ax.set_ylim(-.03,1.045); ax.set_ylabel(r'$\Pr(\mathrm{ready}\mid X=n)$')
ax.legend(frameon=False,loc='center right',fontsize=8)
bx.axhline(q/(1-q),color='#24435b',ls='--',lw=1.4,label=r'Limit $7/3$')
bx.set_ylabel(r'$n\,\Pr(\mathrm{ready}\mid X=n)$')
bx.legend(frameon=False,loc='lower right',fontsize=8)
fig.tight_layout(pad=.5,w_pad=1.8); fig.savefig(here.parent/'reset.pdf'); plt.close(fig)

# Crossover, evaluated without fitting any parameter to the stationary probabilities.
qp=.8; M=np.diag([2.,1.]); I=np.eye(2); pi=np.array([.5,.5]); a=1.5
def B(y):
    # Resolvent of the symmetric generator, evaluated without cancellation at x=0.
    x=np.exp(y)
    return np.ones((2,2))/2+(I-np.ones((2,2))/2)*(x/(x+2/(1-qp)))
def rhs(y,z): return z@(M@B(y)-a*I)
sol=solve_ivp(rhs,(-28.,12.),pi,dense_output=True,rtol=2e-11,atol=1e-13,method='DOP853')
assert sol.success
def profile(x):
    t=np.log(x)
    f=np.array([sol.sol(s)@M@B(s) for s in t])
    return f[:,0]/f.sum(axis=1)+1
fig,ax=plt.subplots(figsize=(6.95,2.96))
setup(ax)
grid=np.geomspace(.018,440,240)
ax.plot(grid,profile(grid),lw=2.4,c='#162f4d',label='Limit equation')
with (here/'crossover.csv').open('w',newline='') as f:
    w=csv.writer(f); w.writerow(['r','n','x','finite_alpha_eff','limiting_profile'])
    for r,col,marker in [(5,orange,'o'),(20,blue,'s'),(80,teal,'^')]:
        ns=np.unique(np.maximum(1,np.round(grid*r).astype(int)))
        ns=ns[ns<=8200]
        pars=qp*M,r*sym,qp,[1.,1.]
        U=flux(*pars,9800)
        H=U.sum(axis=1)
        y=1+U[ns,0]/H[ns]
        assert np.max(abs(y-1-(ns+1)*(H[ns+1]/H[ns]-1)))<1e-7
        x=ns/r; z=profile(x)
        for tup in zip(ns,x,y,z): w.writerow([r,*tup])
        print('profile error at x=10:',r,1+U[10*r,0]/H[10*r]-profile([10])[0])
        ax.plot(x[::7],y[::7],marker,ms=4,mfc='white',mec=col,markeredgewidth=1.0,ls='none',label='$r='+str(r)+'$')
for h in (1.5,2): ax.axhline(h,c='#97a6b1',ls='--',lw=.8)
ax.set_ylim(1.44,2.04); ax.set_ylabel('Effective exponent')
ax.set_xlabel('Count divided by the switching multiplier, $n/r$')
ax.set_xlim(.016,450)
ax.legend(frameon=False,ncol=2,loc='upper left',bbox_to_anchor=(0,.91),fontsize=8)
fig.tight_layout(pad=.45);fig.savefig(here.parent/'crossover.pdf')

# Independent observation check. Keep molecules at birth with probability theta.
# Here we instead thin the already-computed stationary joint pmf, then check flux.
from scipy.stats import binom
obs=np.arange(240)
fig,(ax,bx)=plt.subplots(1,2,figsize=(7.3,2.9))
with (here/'occupancy.csv').open('w',newline='') as f:
    w=csv.writer(f); w.writerow(['model','efficiency','threshold','Pr_exceed','Pr_ready_given_exceed','flux_residual'])
    for label,c in [('independent',teal),('reset',orange)]:
        pmf=Us[label][obs]*q**obs[:,None]
        for theta,ls in [(1.,'-'),(.5,'--')]:
            T=binom.pmf(obs[:,None],obs[None,:],theta)
            Z=T@pmf
            assert np.max(abs(Z.sum(axis=0)-.5))<1e-13
            assert abs(np.dot(obs,Z.sum(axis=1))-theta*(q/2)/(1-q))<1.e-12
            tail=Z[::-1].cumsum(axis=0)[::-1]
            total=tail.sum(axis=1)
            cond=tail[:,0]/total
            sign=1 if label=='independent' else -1
            resid=2*q*(cond-.5)*total-sign*obs*Z[:,int(sign==1)]
            assert np.max(abs(resid[:20]))<1e-13
            assert np.all((cond[1:20]-.5)*sign>0)
            print(label,theta,'m=5',total[5],cond[5])
            for m in range(1,16):
                w.writerow([label,theta,m,total[m],cond[m],resid[m]])
            sty={'color':c,'ls':ls,'lw':1.8,'marker':'o' if theta==1 else 's','ms':3.2}
            ax.plot(obs[:16],cond[:16],**sty)
            bx.plot(obs[:16],total[:16],label=('Independent' if sign==1 else 'Reset') + (', 100%' if theta==1. else ', 50%'),**sty)
for ax0 in (ax,bx):
    ax0.set_xlabel('Observed threshold $m$')
    ax0.set_xlim(-.2,15.2); ax0.set_xticks([0,3,6,9,12,15])
    ax0.grid(axis='y',lw=.5,color='#dde5e8'); ax0.set_axisbelow(True)
ax.set_ylim(0,1)
ax.axhline(.5,c='#5f6b74',ls=':',lw=1.3)
ax.set_ylabel(r'$\Pr(\mathrm{ready}\mid Y\geq m)$')
bx.set_yscale('log')
bx.set_ylabel(r'$\Pr(Y\geq m)$')
bx.legend(frameon=False,loc='lower left',fontsize=7.6)
fig.tight_layout(pad=.55,w_pad=1.4)
fig.savefig(here.parent/'occupancy.pdf')
