"""Check the full amplitude and direction of the joint limit, including reset.
Run from this directory after verify.py. No numerical parameter is fitted.
"""
from pathlib import Path
import csv, math
import numpy as np
from scipy.integrate import solve_ivp
from levels import flux

base=Path(__file__).resolve().parent
K=np.array([[-1.,1.],[2.,-2.]])
pi=np.array([2.,1.])/3
q=.7
cases={'reset':(q*np.array([[0.,1.],[0.,0.]]),np.array([1.,1.])),
       'tie':(q*np.array([[1.,1.],[0.,1.]]),np.array([1.,1.])),
       'mixed':(np.array([[.4,.5],[.2,.3]]),np.array([.8,1.3]))}
with (base/'scaling.csv').open('w',newline='') as f:
    w=csv.writer(f); w.writerow(['case','n_over_r','r','n','finite1','finite2','limit1','limit2','relative_L1'])
    for label,(J,d) in cases.items():
        M=J@np.diag(1/d)/q
        a=pi@M@d/(pi@d)
        L=K@np.diag(1/d)
        P=np.outer(d,pi)/(pi@d)
        I=np.eye(2)
        def A(t):
            # Spectral decomposition of the 2-state resolvent.
            b=(1-q)*np.exp(t)
            return M@(P+(I-P)*b/(b-np.trace(L)))
        c0=(1-q)**a/math.gamma(1+a)
        sol=solve_ivp(lambda t,z:z@(A(t)-a*I),(-30.,4.),c0*pi,method='DOP853',rtol=2e-12,atol=3e-15,dense_output=True)
        assert sol.success
        xs=[.5,2.,10.]
        ref={x:sol.sol(np.log(x))@A(np.log(x)) for x in xs}
        err=[]
        for r in (20,80,320,1280):
            U=flux(J,r*K,q,d,10*r+1800)
            ev=[]
            for x in xs:
                n=int(x*r)
                y=U[n]*n**(1-a)
                e=np.sum(abs(y-ref[x]))/np.sum(abs(ref[x]))
                ev.append(float(e))
                w.writerow([label,x,r,n,*y,*ref[x],e])
            err.append(max(ev))
        print(label,'a',a,'max relative L1 over three x',err)
        assert err[-1]<.004 and err[-1]<err[0]/20
