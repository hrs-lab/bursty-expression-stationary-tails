"""Independent reproduction of the examples from Sec. 6. Python 3 + mpmath.
Run 'python diagonal.py' to write tail_check.csv alongside the script.
All rates use delta = 1. The cap M sends an arrival past M to M.
Row vectors p_n describe (level, phase), and s_n is the flux from levels <n
to levels >=n grouped by phase. Then s_{n+1}=s_n D+p_n L. At 1<=n<M,
p_n(nI+L-Q)=s_n(I-D)+(n+1)p_{n+1}. Elimination backwards gives p_n=s_n R_n.
At M use p_M(MI-Q)=s_M. At 0 solve p0(L-Q-L R1)=0 up to scale.
This is a numerical check with two truncation levels, not a certified bound.
"""
import csv
from pathlib import Path
from mpmath import mp as m

def solve(lam,q,Q,M):
    d=len(lam)
    I=m.eye(d)
    D=m.diag(q)
    L=m.diag(lam)
    R=[None]*(M+1)
    R[M]=(M*I-Q)**-1
    for n in range(M-1,0,-1):
        F=(n+1)*R[n+1]
        R[n]=(I-D+D*F)*(n*I+L-Q-L*F)**-1
    A=(L-Q-L*R[1]).T
    b=m.zeros(d,1)
    b[0]=1
    for i in range(d): A[0,i]=1
    p0=m.lu_solve(A,b).T
    s=p0*L
    P=[m.fsum(p0)]
    for n in range(1,M+1):
        p=s*R[n]
        P.append(m.fsum(p))
        s=s*D+p*L
    total=m.fsum(P)
    return [x/total for x in P]

def run(M,dps):
    m.dps=dps
    sym=m.matrix([[-1,1],[1,-1]])
    Q=m.matrix([['-0.9','0.8','0.1'],['0.5','-1.1','0.6'],['0.2','0.4','-0.6']])
    cases=[
      ('A','5 1 2','0.5 0.7 0.7',Q,{50:'-6.42',65:'-3.01',80:'-1.91'}),
      ('B','0.7 0.35','0.7 0.7',sym,{25:'-5.86',35:'-3.81',45:'-2.74',55:'-2.10'}),
      ('C','0 1','0.8 0.5',sym,{25:'-5.28',35:'-2.84',45:'-1.65'}),
      ('D','0 0.5','0.5 0.5',sym,{25:'-2.66',35:'-1.43',45:'-1.62'}),
      ('r=0.2','1.6 0.8','0.8 0.8',m.mpf('0.2')*sym,{120:'0.806140'}),
      ('r=20','1.6 0.8','0.8 0.8',20*sym,{120:'0.803804'})]
    rows=[]
    for name,l,qs,Q,reported in cases:
        lam=list(map(m.mpf,l.split()))
        q=list(map(m.mpf,qs.split()))
        top=max(qi for qi,li in zip(q,lam) if li>0)
        alpha=max(li for qi,li in zip(q,lam) if qi==top)/top
        P=solve(lam,q,Q,M)
        assert min(P)>0
        for n,original in reported.items():
            ratio=P[n+1]/P[n]
            pred=top*(n+alpha)/(n+1)
            err=1000*(ratio/pred-1)
            effective=1+(n+1)*(ratio/top-1)
            if name in ('C','D'):
                # Independent exact check. P(z) = 2F1(a,b;2;z-1) with a+b=2+alpha, ab=alpha.
                a=(2+alpha+m.sqrt(4+alpha**2))/2
                b=2+alpha-a
                check=(a+n)*(b+n)/((n+2)*(n+1))*m.hyp2f1(a+n+1,b+n+1,3+n,-1)/m.hyp2f1(a+n,b+n,2+n,-1)
                assert abs(ratio-check)<m.mpf('1e-30')
            rows.append([name,n,original,('ratio' if name.startswith('r') else '1000*(ratio/pred-1)'),ratio,pred,err,effective,P[n]])
    return rows
if __name__=='__main__':
    first=run(260,50)
    second=run(520,80)
    fmt=lambda x:m.nstr(x,18)
    with Path(__file__).with_name('tail_check.csv').open('w',encoding='utf-8-sig',newline='') as f:
        out=csv.writer(f)
        out.writerow(['case','n','initial_draft','initial_draft_unit','ratio_520','pred_local','signed_rel_error_x1000','alpha_eff','P_n_520','abs_ratio_difference_260_vs_520'])
        for small,large in zip(first,second):
            diff=abs(large[4]-small[4])
            row=large[:4]+[fmt(x) for x in large[4:]]+[fmt(diff)]
            print(*row)
            out.writerow(row)
