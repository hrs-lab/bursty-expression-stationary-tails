"""Rescaled recursion for a capped marked batch model with common q."""
import numpy as np
from scipy.linalg import solve

def nullrow(H):
    A=H.T.copy()
    A[0]=1
    b=np.zeros(len(A)); b[0]=1
    return solve(A,b)

def flux(J,K,q,delta,N):
    # J_ij is the rate of an entire batch i -> j. Unmarked generator K.
    # s_n is the row of rates of crossing from below n, sorted by source.
    # L holds row sums of J, B is the stochastic destination matrix.
    # s_(n+1)=q*s_n+p_n L.  At interior levels,
    # p_n (n Delta+L-K)=(1-q)s_n B+(n+1)p_(n+1) Delta.
    # At N, p_N (N Delta-K+L-J)=s_N B.  Eliminate via p_n=s_n H_n.
    # To avoid underflow propagate s_n/q^n. Output u_n=p_n/q^n.
    J=np.array(J,dtype=float); K=np.array(K,dtype=float)
    d=len(J); D=np.diag(delta); L=np.diag(J.sum(axis=1))
    B=np.divide(J,L.diagonal()[:,None],out=np.eye(d),where=L.diagonal()[:,None]>0)
    H=np.empty((N+1,d,d))
    H[N]=B@np.linalg.inv(N*D-K+L-J)
    for n in range(N-1,0,-1):
        C=(n+1)*H[n+1]@D
        H[n]=((1-q)*B+q*C)@np.linalg.inv(n*D+L-K-L@C)
    U=np.zeros((N+1,d))
    U[0]=nullrow(L-K-L@H[1]@D)
    s=U[0]@L/q
    for n in range(1,N+1):
        U[n]=s@H[n]
        s+=U[n]@L/q
    U/=np.dot(q**np.arange(N+1),U.sum(axis=1))
    assert np.min(U)>-1.e-11
    return U
