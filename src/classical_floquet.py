"""Classical (product-state / coherent-field) description vs exact, for the driven Rabi model, in the gauge-corrected family.

Static part : best product-state fidelity  max_{alpha,beta,phi} |<phi (x) beta|U_alpha psi_C>|^2  versus the invariant
              minimum / conditional photon number N_cond.
Dynamic part: time-dependent mean field (coherent field (x) qubit, TDVP) in gauge alpha versus exact evolution, same drive ramp.
"""
import numpy as np, scipy.linalg as sl, scipy.optimize as so, logging, sys
sys.path.insert(0,".")
import floquet_rabi as FR
sx=FR.sx; sy=FR.sy; sz=FR.sz

def coh(beta,Nc):
    n=np.arange(Nc); lg=np.array([0.5*np.sum(np.log(np.arange(1,k+1))) for k in n]) if False else None
    from math import lgamma
    c=np.array([np.exp(-0.5*abs(beta)**2+k*np.log(abs(beta)+1e-300)-0.5*lgamma(k+1))*np.exp(1j*k*np.angle(beta)) for k in range(Nc)])
    if abs(beta)<1e-14: c=np.zeros(Nc,complex); c[0]=1
    return c/np.linalg.norm(c)

def Ualpha(R,al): return sl.expm(-1j*al*R.eta*R.G@R.X)

def prod_fid(R,psi_alpha,beta):
    M=psi_alpha.reshape(R.Nc,2); v=coh(beta,R.Nc).conj()@M      # qubit vector <beta|psi>
    return np.vdot(v,v).real, v/np.linalg.norm(v)
def best_product(R,psi_C,alphas=None,fixed_alpha=None):
    best=(0,None)
    def f(x):
        al,br,bi=x if fixed_alpha is None else (fixed_alpha,x[0],x[1])
        return -prod_fid(R,Ualpha(R,al)@psi_C,br+1j*bi)[0]
    starts=[(0.5,0.0,0.0),(0.5,0.3,0.0),(0.5,-0.3,0.2),(0.2,0.0,0.3)] if fixed_alpha is None else [(0.0,0.0),(0.3,0.0),(-0.3,0.2)]
    for s0 in starts:
        r=so.minimize(f,s0,method="Nelder-Mead",options=dict(xatol=1e-6,fatol=1e-10,maxiter=600))
        if -r.fun>best[0]: best=(-r.fun,r.x)
    return best

def static_ensemble(log):
    log.info("STATIC: best product-state fidelity (any gauge) vs N_cond")
    log.info(f"{'state':34s} {'n_C(total)':>9s} {'n_c,min':>8s} {'N_cond':>8s} | {'1-Fprod(any gauge)':>18s} {'1-Fprod(Coul)':>13s} {'1-Fprod(dip)':>12s}  best alpha")
    cases=[]
    for g,D in ((0.3,0.7),(0.6,0.7),(0.8,0.7),(1.0,0.7),(0.8,0.3),(0.5,1.5)):
        R=FR.Rabi(g,D,40); cases.append((f"GS g={g} D={D}",R,R.ground()))
    R=FR.Rabi(0.8,0.7,40)
    for kind,Om,F in (("x",3.0,0.2),("x",3.0,0.5),("p",3.0,0.2),("p",3.0,0.5),("p",1.4,0.2)):
        traj,ov,qe=R.floquet(F,Om,kind,nsteps=160)
        for k in (0,len(traj)//3):
            cases.append((f"Floquet {kind} Om={Om} F={F} t/T={k/len(traj):.2f}",R,traj[k]))
    rows=[]
    for name,R,psi in cases:
        co=FR.parabola_coeffs(R,psi); ncmin=co[3]-co[4]**2/(4*co[5]); Nc_,_=FR.Ncond(R,psi)
        fb,xb=best_product(R,psi); f0,_=best_product(R,psi,fixed_alpha=0.0); f1,_=best_product(R,psi,fixed_alpha=1.0)
        log.info(f"{name:34s} {co[0]:9.4f} {ncmin:8.4f} {Nc_:8.4f} | {1-fb:18.4f} {1-f0:13.4f} {1-f1:12.4f}  {xb[0]:.3f}")
        rows.append((Nc_,1-fb,co[3],1-f0,1-f1))
    r=np.array(rows)
    log.info(f"correlation corr(N_cond, 1-Fprod_anygauge) = {np.corrcoef(r[:,0],r[:,1])[0,1]:.4f}; corr(centred total n_c0, 1-Fprod_any) = {np.corrcoef(r[:,2],r[:,1])[0,1]:.4f}; corr(N_cond,1-Fprod_Coulomb) = {np.corrcoef(r[:,0],r[:,3])[0,1]:.4f}")
    # ratio
    log.info("ratio (1-Fprod_anygauge)/N_cond: "+", ".join(f"{a:.2f}" for a in r[:,1]/np.maximum(r[:,0],1e-9)))

# ---------------- dynamic mean field ----------------
def mf_rhs(t,y,al,R,F,Om,kind,ramp,tr):
    phi=y[:2]; beta=y[2]
    om=R.w; Dl=R.D; eta=R.eta; g=R.g
    kap=2*eta*(1-al); e=np.exp(-kap**2/2)
    s=np.sin(np.pi*t/(2*tr))**2 if t<tr else 1.0
    Ft=F*s*np.cos(Om*t) if ramp else F*np.cos(Om*t)
    xb=2*beta.real; pb=2*beta.imag
    Fx=Ft if kind=="x" else 0.0; Fp=Ft if kind=="p" else 0.0
    h=Dl*e*(sz*np.cos(kap*xb)+sy*np.sin(kap*xb))+(al*g*pb+Fp*2*al*eta)*sx
    mz=(phi.conj()@sz@phi).real; my=(phi.conj()@sy@phi).real; mx=(phi.conj()@sx@phi).real
    dphi=-1j*(h@phi)
    dbeta=-1j*(om*beta+1j*al*g*mx+Dl*e*kap*(-mz*np.sin(kap*xb)+my*np.cos(kap*xb))+Fx+1j*Fp)
    return np.concatenate([dphi,[dbeta]])
def rk4(f,t,y,dt,*args):
    k1=f(t,y,*args); k2=f(t+dt/2,y+dt/2*k1,*args); k3=f(t+dt/2,y+dt/2*k2,*args); k4=f(t+dt,y+dt*k3,*args); return y+dt/6*(k1+2*k2+2*k3+k4)

def exact_rhs(t,psi,R,F,Om,kind,tr):
    s=np.sin(np.pi*t/(2*tr))**2 if t<tr else 1.0
    Dr=R.X if kind=="x" else R.P
    return -1j*((R.H0+F*s*np.cos(Om*t)*Dr)@psi)

def dynamic(R,F,Om,kind,log,alphas=(0.0,0.25,0.5,0.75,1.0),ncyc_ramp=12,dt=0.01):
    T=2*np.pi/Om; tr=ncyc_ramp*T; tend=tr+2*T; nst=int(tend/dt)
    psi=R.ground().astype(complex); traj=[psi]; ts=[0.0]
    for k in range(nst):
        t=k*dt; psi=rk4(exact_rhs,t,psi,dt,R,F,Om,kind,tr); psi/=np.linalg.norm(psi); traj.append(psi); ts.append((k+1)*dt)
    ts=np.array(ts); last=ts>=tr+T-1e-9
    out={}
    # exact conditional quantities in last cycle (Coulomb frame, invariants)
    nc=[FR.Ncond(R,traj[i])[0] for i in np.where(last)[0][::10]]
    co=np.array([FR.parabola_coeffs(R,traj[i]) for i in np.where(last)[0][::10]])
    out["Ncond"]=np.mean(nc); out["nc0"]=co[:,3].mean(); out["n0"]=co[:,0].mean()
    for al in alphas:
        Ua=Ualpha(R,al); psi0=Ua@traj[0]
        # initial product from best coherent product at this alpha
        f=lambda x:-prod_fid(R,psi0,x[0]+1j*x[1])[0]
        r=min((so.minimize(f,s0,method="Nelder-Mead",options=dict(xatol=1e-7,fatol=1e-12)) for s0 in ((0,0),(0.3,0),(-0.3,0.2))),key=lambda q:q.fun)
        beta0=r.x[0]+1j*r.x[1]; _,phi0=prod_fid(R,psi0,beta0)
        y=np.concatenate([phi0,[beta0]]); fid=[]; 
        for k in range(nst):
            t=k*dt; y=rk4(mf_rhs,t,y,dt,al,R,F,Om,kind,True,tr)
            if ts[k+1]>=tr+T-1e-9 and (k%10==0):
                psi_al=Ua@traj[k+1]; v=np.kron(coh(y[2],R.Nc),y[:2]/np.linalg.norm(y[:2]))
                fid.append(abs(np.vdot(v,psi_al))**2)
        out[al]=(1-np.mean(fid), -r.fun)
    return out

if __name__=="__main__":
    logging.basicConfig(level=logging.INFO,format="%(message)s"); log=logging.getLogger()
    mode=sys.argv[1] if len(sys.argv)>1 else "static"
    if mode=="static": static_ensemble(log)
    else:
        R=FR.Rabi(0.8,0.7,40)
        for kind,Om,F in (("x",3.0,0.2),("x",3.0,0.5),("p",3.0,0.2),("p",3.0,0.5)):
            o=dynamic(R,F,Om,kind,log)
            s=", ".join(f"alpha={a}: 1-F_MF={o[a][0]:.4f}" for a in (0.0,0.25,0.5,0.75,1.0))
            log.info(f"drive {kind} Om={Om} F={F}: <N_cond>={o['Ncond']:.4f} <centred total>={o['nc0']:.4f} <n0>={o['n0']:.4f} | {s}")
