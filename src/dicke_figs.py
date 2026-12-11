import numpy as np, os
import makefigs as M           # style + palette
import dicke_gi as G
from scipy.linalg import expm
plt=M.plt; CB=M.CB
OUT=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figs")
os.makedirs(OUT,exist_ok=True)

def moments(Ns,g,Nc,selfpol=True,wc=1.0,wx=1.0):
    H,a,ad,IS,Gm=G.dicke_GI(Ns,Nc,wc,wx,g,selfpol)
    E,V=np.linalg.eigh(H); psi=V[:,0]
    num=np.kron(IS,ad@a); Gop=np.kron(Gm,np.eye(Nc)); p=np.kron(IS,1j*(ad-a))
    n0=float(np.real(psi.conj()@num@psi)); Q=float(np.real(psi.conj()@(Gop@Gop)@psi))
    Cl=float(np.real(psi.conj()@(Gop@p)@psi))
    return n0,Cl,Q

# Order-parameter density for the superradiant transition: <Jx>=0 exactly at any finite Ns
# (the Dicke Hamiltonian, standard or gauge-invariant, commutes with the Z2 parity
# Pi = exp[i*pi*(a^dag a + Jz + Ns/2)], under which a->-a and Jx,Jy->-Jx,-Jy, so the
# non-degenerate ground state has <Jx>=0 identically -- verified numerically to ~1e-20).
# The finite-size fingerprint of superradiance is instead the *fluctuation* <Jx^2>/Ns^2,
# the intensive quantity whose Ns->infinity limit is the square of the mean-field order
# parameter (Jx/Ns)^2: it is O(1/Ns) (vanishing) in the normal phase and approaches a
# finite g-dependent constant above g_c in the superradiant phase. Since G=2Jx/sqrt(Ns),
# <Jx^2>/Ns^2 = Q/(4 Ns), directly expressed through the curvature Q already computed above.
def order_param(Ns,g,Nc,selfpol=True,wc=1.0,wx=1.0):
    _,_,Q=moments(Ns,g,Nc,selfpol,wc,wx)
    return Q/(4*Ns)
def ncut(Ns,g): return int(max(24, 20+34*g))

cols=[CB["blue"],CB["orange"],CB["green"],CB["purple"]]

# Mean-field (thermodynamic-limit) superradiant critical coupling of the standard
# (uncorrected, D=0) Dicke Hamiltonian, from Holstein-Primakoff linearization +
# Bogoliubov stability analysis of H = wc a^dag a + wx b^dag b
#   + i*g*wc/sqrt(Ns) * (a^dag - a) * sqrt(Ns/2)*(b+b^dag);
# instability threshold at g_c = (1/2) sqrt(wx/wc).
def gc_meanfield(wc=1.0, wx=1.0): return 0.5*np.sqrt(wx/wc)

# ---- Fig 15: GI parabolas ----
def fig_parabolas():
    # moments() is evaluated in the dipole-gauge ground state, so lambda = g(1-alpha)
    g=0.8; als=np.linspace(-0.2,1.2,400); lam=g*(1-als)
    fig,ax=plt.subplots(figsize=(5.4,4.0))
    for Ns,c in zip((1,2,3,4),cols):
        n0,Cl,Q=moments(Ns,g,ncut(Ns,g),selfpol=True)
        ax.plot(als,n0+Cl*lam+Q*lam**2,color=c,label=fr"$N_s={Ns}$ ($Q={Q:.2f}$)")
        am=1+Cl/(2*Q*g); ax.scatter([am],[n0-Cl**2/(4*Q)],color=c,s=22,zorder=5,edgecolor="k",linewidth=0.4)
    ax.axvline(0,color=CB["black"],lw=0.7,ls=":"); ax.axvline(1,color=CB["black"],lw=0.7,ls=":")
    ax.set_xlabel(r"gauge parameter $\alpha$ (Coulomb$=0$, dipole$=1$)"); ax.set_ylabel(r"$\langle a^{\dagger}a\rangle_{\alpha}$")
    ax.set_xlim(-0.2,1.2); ax.set_ylim(0,0.55); ax.legend(loc="upper center",ncol=2,fontsize=8.5)
    M.save(fig,"15_dicke_gauge_parabolas",fixed=True)

# ---- Fig 16: curvature GI vs standard (the headline) ----
def fig_curvature():
    gs=np.linspace(0.05,1.0,26)
    fig,ax=plt.subplots(figsize=(5.4,4.0))
    for Ns,c in zip((1,2,3,4),cols):
        Qg=[moments(Ns,g,ncut(Ns,g),selfpol=True)[2]  for g in gs]
        Qs=[moments(Ns,g,ncut(Ns,g),selfpol=False)[2] for g in gs]
        ax.plot(gs,Qg,color=c,lw=1.8,label=fr"$N_s={Ns}$")
        ax.plot(gs,Qs,color=c,lw=1.1,ls=(0,(4,2)),alpha=0.9)
    ax.axhline(1.0,color=CB["black"],lw=0.7,ls=":")
    ax.plot([],[],color=CB["black"],lw=1.8,label="gauge-invariant (with self-energy)")
    ax.plot([],[],color=CB["black"],lw=1.1,ls=(0,(4,2)),label="standard (no self-energy)")
    ax.set_xlabel(r"coupling $g$"); ax.set_ylabel(r"curvature $Q=\langle G^{2}\rangle$")
    ax.set_xlim(0,1.0); ax.legend(loc="upper left",ncol=2,fontsize=8.2)
    M.save(fig,"16_dicke_curvature_vs_g",fixed=True)

# ---- Fig 17: discriminant GI ----
def fig_discriminant():
    gs=np.linspace(0.05,1.0,26)
    fig,ax=plt.subplots(figsize=(5.4,4.0))
    for Ns,c in zip((1,2,3,4),cols):
        Dv=[]
        for g in gs:
            n0,Cl,Q=moments(Ns,g,ncut(Ns,g),selfpol=True); Dv.append(Cl**2-4*Q*n0)
        ax.plot(gs,Dv,color=c,marker="o",ms=3,lw=1.4,label=fr"$N_s={Ns}$")
    ax.axhline(0,color=CB["black"],lw=0.7,ls=":")
    ax.set_xlabel(r"coupling $g$"); ax.set_ylabel(r"$\mathcal{D}=C^{2}-4Q\langle a^{\dagger}a\rangle_{0}$")
    ax.set_xlim(0,1.0); ax.legend(loc="lower left",ncol=2,fontsize=8.5)
    ax.set_title(r"$\mathcal{D}<0$ (gauge-invariant Dicke): minimum stays positive")
    M.save(fig,"17_dicke_discriminant")

# ---- Fig 18: gauge of minimal photon content vs g (GI vs standard) ----
def fig_alpha_min():
    gs=np.linspace(0.05,1.0,26); gc=gc_meanfield()
    fig,ax=plt.subplots(figsize=(5.4,4.0))
    for Ns,c in zip((1,2,3,4),cols):
        amG=[]; amS=[]
        for g in gs:
            n0,Cl,Q=moments(Ns,g,ncut(Ns,g),selfpol=True);  amG.append(1+Cl/(2*Q*g))
            n0,Cl,Q=moments(Ns,g,ncut(Ns,g),selfpol=False); amS.append(1+Cl/(2*Q*g))
        ax.plot(gs,amG,color=c,lw=1.8,label=fr"$N_s={Ns}$")
        ax.plot(gs,amS,color=c,lw=1.1,ls=(0,(4,2)),alpha=0.9)
    ax.axhline(0.5,color=CB["black"],lw=0.8,zorder=1,label=r"$N_s\to\infty$")   # thermodynamic limit wx/(wc+wx)
    ax.axvline(gc,color=CB["black"],lw=0.9,ls=":")
    ax.annotate(r"$g_c$",xy=(gc,1.0),xycoords=("data","axes fraction"),xytext=(4,-3),textcoords="offset points",va="top",ha="left",fontsize=9)
    ax.plot([],[],color=CB["black"],lw=1.8,label="gauge-invariant (with self-energy)")
    ax.plot([],[],color=CB["black"],lw=1.1,ls=(0,(4,2)),label="standard (no self-energy)")
    ax.set_xlabel(r"coupling $g$"); ax.set_ylabel(r"gauge of minimal photon content $\alpha_{\min}$")
    ax.set_xlim(0,1.0); ax.set_ylim(0,0.54); ax.legend(loc="lower left",ncol=2,fontsize=8.0)
    M.save(fig,"18_dicke_alpha_min_vs_g",fixed=True)

# ---- Fig 19: invariant minimal photon number vs g (GI vs standard) ----
def fig_min_photon():
    gs=np.linspace(0.05,1.0,26); gc=gc_meanfield()
    fig,ax=plt.subplots(figsize=(5.4,4.0))
    for Ns,c in zip((1,2,3,4),cols):
        nmG=[]; nmS=[]
        for g in gs:
            n0,Cl,Q=moments(Ns,g,ncut(Ns,g),selfpol=True);  nmG.append(n0-Cl**2/(4*Q))
            n0,Cl,Q=moments(Ns,g,ncut(Ns,g),selfpol=False); nmS.append(n0-Cl**2/(4*Q))
        ax.plot(gs,nmG,color=c,lw=1.8,label=fr"$N_s={Ns}$")
        ax.plot(gs,nmS,color=c,lw=1.1,ls=(0,(4,2)),alpha=0.9)
    gf=np.linspace(0,1,200); r=np.sqrt(1+gf**2)
    ax.plot(gf,(r-1)**2/(4*r),color=CB["black"],lw=0.8,zorder=1,label=r"$N_s\to\infty$")   # thermodynamic limit (R-S)^2/(4RS)
    ax.axvline(gc,color=CB["black"],lw=0.9,ls=":")
    ax.annotate(r"$g_c$",xy=(gc,1.0),xycoords=("data","axes fraction"),xytext=(4,-3),textcoords="offset points",va="top",ha="left",fontsize=9)
    ax.plot([],[],color=CB["black"],lw=1.8,label="gauge-invariant (with self-energy)")
    ax.plot([],[],color=CB["black"],lw=1.1,ls=(0,(4,2)),label="standard (no self-energy)")
    ax.set_xlabel(r"coupling $g$"); ax.set_ylabel(r"$\langle a^{\dagger}a\rangle_{\min}$")
    ax.set_xlim(0,1.0); ax.set_ylim(bottom=0); ax.legend(loc="upper left",ncol=2,fontsize=8.0)
    M.save(fig,"19_dicke_min_photon_vs_g",fixed=True)

# ---- Fig 20: superradiant order-parameter density <Jx^2>/Ns^2 (GI vs standard) ----
def fig_order_parameter():
    gs=np.linspace(0.05,1.0,26); gc=gc_meanfield()
    fig,ax=plt.subplots(figsize=(5.4,4.0))
    for Ns,c in zip((1,2,3,4),cols):
        opG=[order_param(Ns,g,ncut(Ns,g),selfpol=True)  for g in gs]
        opS=[order_param(Ns,g,ncut(Ns,g),selfpol=False) for g in gs]
        ax.plot(gs,opG,color=c,lw=1.8,label=fr"$N_s={Ns}$")
        ax.plot(gs,opS,color=c,lw=1.1,ls=(0,(4,2)),alpha=0.9)
    ax.axvline(gc,color=CB["black"],lw=0.9,ls=":")
    ax.annotate(r"$g_c$",xy=(gc,1.0),xycoords=("data","axes fraction"),xytext=(4,-3),textcoords="offset points",va="top",ha="left",fontsize=9)
    ax.plot([],[],color=CB["black"],lw=1.8,label="gauge-invariant (with self-energy)")
    ax.plot([],[],color=CB["black"],lw=1.1,ls=(0,(4,2)),label="standard (no self-energy)")
    ax.set_xlabel(r"coupling $g$"); ax.set_ylabel(r"$\langle \hat J_x^{2}\rangle/N_s^{2}$")
    ax.set_xlim(0,1.0); ax.set_ylim(0,0.335)
    ax.legend(loc="upper center",ncol=3,fontsize=7.6,columnspacing=1.0,handlelength=1.6)
    ax.set_title(r"Order-parameter density: $\langle\hat J_x\rangle=0$, but not its fluctuation")
    M.save(fig,"20_dicke_order_parameter")

if __name__=="__main__":
    # convergence guard
    print("Ncut convergence (Ns=4, GI):")
    for g in (0.6,1.0):
        for nc in (ncut(4,g), ncut(4,g)+14):
            print(f"  g={g} Nc={nc}:", np.round(moments(4,g,nc,True),5))
    for f in (fig_parabolas,fig_curvature,fig_discriminant,fig_alpha_min,fig_min_photon,fig_order_parameter): f()
    print("DONE")
