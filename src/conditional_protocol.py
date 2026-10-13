import sys; sys.path.insert(0,"/Users/arkadutta/Downloads/Gauge_photon/src")
import numpy as np, dicke_gi as DG

def analyse(H, Gm, Nc, dimS):
    E,V=np.linalg.eigh(H); psi=V[:,0].reshape(dimS,Nc)       # (spin, boson)
    n=np.arange(Nc); a=np.diag(np.sqrt(n[1:]),1); ad=a.T; x=a+ad; p=1j*(ad-a)
    ex=lambda O,ph: float(np.real(np.vdot(ph,ph@O.T) if False else np.einsum('sb,bc,sc->',ph.conj(),O,ph)))
    # full-state moments
    nfull=ex(ad@a,psi); x2=ex(x@x,psi); p2=ex(p@p,psi)
    Gpsi=Gm@psi
    Q=float(np.real(np.vdot(Gpsi,Gpsi))); C=float(np.real(np.einsum('sb,bc,sc->',psi.conj(),p,Gpsi)))  # <G p>
    nmin=nfull-C*C/(4*Q)
    # conditional protocol: project onto eigenspaces of G (grouped by eigenvalue)
    w,U=np.linalg.eigh(Gm); w=np.round(w,9)
    Ncond=0.0; Ncond_x=0.0
    for s in np.unique(w):
        P=U[:,w==s]; ph=P.conj().T@psi                      # components in G=s eigenspace
        Ps=float(np.real(np.vdot(ph,ph)))
        if Ps<1e-14: continue
        ph=ph/np.sqrt(Ps)
        mx=ex(x,ph); mp=ex(p,ph)
        vx=ex(x@x,ph)-mx**2; vp=ex(p@p,ph)-mp**2
        Ncond+=Ps*0.25*(vx+vp-2)
    return nfull,nmin,Ncond,Q

sx=np.array([[0,1],[1,0.]]); sz=np.diag([1.,-1])
Nc=70; n=np.arange(Nc); a=np.diag(np.sqrt(n[1:]),1); ad=a.T
print("QRM, dipole frame H_D = a^dag a + D sz + g sx p")
for g,D in [(0.3,0.7),(0.6,0.7),(0.8,0.7),(1.0,0.7),(0.8,0.3),(0.5,1.5)]:
    H=np.kron(np.eye(2),ad@a)+D*np.kron(sz,np.eye(Nc))+g*np.kron(sx,1j*(ad-a))
    nf,nm,nc,Q=analyse(H,sx,Nc,2)
    print(f" g={g} D={D}: n_dipole={nf:.5f}  n_min(parabola)={nm:.6f}  N_cond(protocol)={nc:.6f}  diff={abs(nm-nc):.1e}")
print("Dicke GI (dipole frame), Nc=40")
for Ns in (2,3):
  for g in (0.4,0.8):
    H,a_,ad_,IS,Gm=DG.dicke_GI(Ns,40,1.0,1.0,g,True)
    nf,nm,nc,Q=analyse(H,Gm,40,2**Ns)
    print(f" Ns={Ns} g={g}: n_dipole={nf:.5f} n_min={nm:.6f} N_cond={nc:.6f}  n_min-N_cond={nm-nc:+.2e}  Q={Q:.3f}")
