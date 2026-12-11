"""Driven quantum Rabi model in the gauge-corrected family: Floquet state, parabola, centred minimum, conditional protocol.

Reference frame = corrected Coulomb gauge (lambda=0):  H_C = w a^dag a + D[sz cos(2 eta x) + sy sin(2 eta x)],  x=a+a^dag
Drive: F cos(Omega t) * x   (gauge-invariant)   or   F cos(Omega t) * p_C  (shifts by 2 lambda G in gauge lambda).
Gauge-lambda state: U_lambda psi,  U_lambda = exp[i lambda sx x]  (G = sx).
"""
import numpy as np, scipy.linalg as sl, argparse, logging
sx=np.array([[0,1],[1,0]],complex); sy=np.array([[0,-1j],[1j,0]]); sz=np.diag([1.,-1]).astype(complex); I2=np.eye(2)

class Rabi:
    def __init__(s,g,D,Nc=70,w=1.0):
        s.g,s.D,s.Nc,s.w=g,D,Nc,w; s.eta=g/w
        n=np.arange(Nc); a=np.diag(np.sqrt(n[1:]),1).astype(complex)
        s.A=np.kron(a,I2); s.Ad=s.A.conj().T; s.X=s.A+s.Ad; s.P=1j*(s.Ad-s.A); s.N=s.Ad@s.A
        s.G=np.kron(np.eye(Nc),sx)
        xa=a+a.conj().T; ev,V=np.linalg.eigh(xa)
        cs=lambda f:(V*f(2*s.eta*ev))@V.conj().T
        s.H0=w*s.N+D*(np.kron(cs(np.cos),sz)+np.kron(cs(np.sin),sy))
    def ground(s):
        E,V=np.linalg.eigh(s.H0); return V[:,0]
    def floquet(s,F,Om,kind,nsteps=400):
        Dr=s.X if kind=="x" else s.P
        T=2*np.pi/Om; dt=T/nsteps
        Us=[]; U=np.eye(2*s.Nc,dtype=complex)
        for k in range(nsteps):
            t=(k+0.5)*dt; Uk=sl.expm(-1j*(s.H0+F*np.cos(Om*t)*Dr)*dt); Us.append(Uk)
        UT=np.eye(2*s.Nc,dtype=complex)
        for Uk in Us: UT=Uk@UT
        ev,V=np.linalg.eig(UT)
        g0=s.ground(); ov=np.abs(V.conj().T@g0)**2; k0=np.argmax(ov)
        phi=V[:,k0]; phi/=np.linalg.norm(phi)
        traj=[phi]; psi=phi
        for Uk in Us[:-1]:
            psi=Uk@psi; traj.append(psi)
        return np.array(traj),ov[k0],np.angle(ev[k0])

def ex(psi,O): return (psi.conj()@O@psi)
def parabola_coeffs(R,psi):
    n0=ex(psi,R.N).real; C=ex(psi,R.G@R.P).real; Q=ex(psi,R.G@R.G).real
    a=ex(psi,R.A); Gm=ex(psi,R.G).real; pm=ex(psi,R.P).real
    nc0=n0-abs(a)**2; Cc=C-Gm*pm; Qc=Q-Gm**2
    return n0,C,Q,nc0,Cc,Qc
def n_lambda(R,psi,lam,centred=False):
    w=sl.expm(1j*lam*R.G@R.X)@psi
    n=ex(w,R.N).real
    return n-abs(ex(w,R.A))**2 if centred else n
def Ncond(R,psi):
    """conditional centred photon number, plus conditional means (m^x_s, m_s) and weights."""
    ev,U=np.linalg.eigh(np.kron(np.eye(1),R.G[:2,:2])) if False else (None,None)
    out=0; means=[]
    nb=R.Nc; M=psi.reshape(nb,2)
    a=np.diag(np.sqrt(np.arange(1,nb)),1); ad=a.T; x=a+ad; p=1j*(ad-a); nn=ad@a
    wv,Uv=np.linalg.eigh(sx)
    for k,s in enumerate(wv):
        ph=M@Uv[:,k].conj(); w=np.vdot(ph,ph).real
        if w<1e-14: continue
        ph=ph/np.sqrt(w); e=lambda O:np.vdot(ph,O@ph)
        mx,mp=e(x).real,e(p).real; vx=e(x@x).real-mx**2; vp=e(p@p).real-mp**2
        out+=w*0.25*(vx+vp-2); means.append((s,w,mx,mp))
    return out,means

def analyse(R,F,Om,kind,nt_check=6,log=None):
    traj,ov,qe=R.floquet(F,Om,kind); nt=len(traj)
    res=dict(overlap=ov)
    # parabola checks at a few times
    idx=np.linspace(0,nt-1,nt_check,dtype=int); worst=0; worst_c=0
    for k in idx:
        n0,C,Q,nc0,Cc,Qc=parabola_coeffs(R,traj[k])
        for lam in (-0.5,0.3,0.8):
            worst=max(worst,abs(n_lambda(R,traj[k],lam)-(n0+C*lam+Q*lam**2)))
            worst_c=max(worst_c,abs(n_lambda(R,traj[k],lam,True)-(nc0+Cc*lam+Qc*lam**2)))
    res["parab_err"]=worst; res["parab_err_centred"]=worst_c
    co=np.array([parabola_coeffs(R,psi) for psi in traj])   # n0,C,Q,nc0,Cc,Qc
    nmin=co[:,0]-co[:,1]**2/(4*co[:,2]); ncmin=co[:,3]-co[:,4]**2/(4*co[:,5])
    res["n0_avg"]=co[:,0].mean(); res["nmin_inst_avg"]=nmin.mean()
    res["nmin_of_avg"]=co[:,0].mean()-co[:,1].mean()**2/(4*co[:,2].mean())
    res["ncmin_inst_avg"]=ncmin.mean()
    res["ncmin_of_avg"]=co[:,3].mean()-co[:,4].mean()**2/(4*co[:,5].mean())
    res["nc0_avg"]=co[:,3].mean(); res["a_amp_max"]=max(abs(ex(p_,R.A)) for p_ in traj)
    # conditional protocol along cycle
    nc=[];corr=[]
    for k in range(0,nt,max(1,nt//40)):
        v,means=Ncond(R,traj[k]); nc.append(v)
        n0,C,Q,_,_,_=parabola_coeffs(R,traj[k]); nm=n0-C**2/(4*Q)
        corr.append(nm-v)
    res["Ncond_avg"]=np.mean(nc); res["nmin_minus_Ncond_avg"]=np.mean(corr); res["nmin_minus_Ncond_max"]=np.max(np.abs(corr))
    res["nc_minus_Ncond"]=np.mean([ (parabola_coeffs(R,traj[k])[3]-parabola_coeffs(R,traj[k])[4]**2/(4*parabola_coeffs(R,traj[k])[5]))-Ncond(R,traj[k])[0] for k in range(0,nt,max(1,nt//40))])
    return res,co

if __name__=="__main__":
    logging.basicConfig(level=logging.INFO,format="%(message)s"); log=logging.getLogger()
    ap=argparse.ArgumentParser(); ap.add_argument("--g",type=float,default=0.8); ap.add_argument("--D",type=float,default=0.7)
    ap.add_argument("--Nc",type=int,default=60); a=ap.parse_args()
    R=Rabi(a.g,a.D,a.Nc)
    g0=R.ground(); n0,C,Q,nc0,Cc,Qc=parabola_coeffs(R,g0)
    log.info(f"undriven GS: n_C={n0:.5f} C={C:.5f} Q={Q:.5f} n_min={n0-C*C/4/Q:.5f}  (centred identical: {nc0-Cc*Cc/4/Qc:.5f})")
    for kind in ("x","p"):
        for Om,F in ((3.0,0.2),(3.0,0.5),(1.4,0.2),(1.4,0.5)):
            r,_=analyse(R,F,Om,kind)
            log.info(f"drive {kind}  Om={Om} F={F}: overlap={r['overlap']:.3f} parab_err={r['parab_err']:.1e}/{r['parab_err_centred']:.1e}  <n0>={r['n0_avg']:.4f} nmin(avg-of-inst)={r['nmin_inst_avg']:.4f} nmin(of-avg)={r['nmin_of_avg']:.4f}  centred: <nc0>={r['nc0_avg']:.4f} ncmin inst={r['ncmin_inst_avg']:.4f} of-avg={r['ncmin_of_avg']:.4f}  Ncond={r['Ncond_avg']:.4f} nmin-Ncond={r['nmin_minus_Ncond_avg']:.2e} (max {r['nmin_minus_Ncond_max']:.1e}) |<a>|max={r['a_amp_max']:.3f}")
