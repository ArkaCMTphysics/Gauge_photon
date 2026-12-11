"""Dicke model in the permutation-symmetric (j=Ns/2) sector, same Hamiltonian as dicke_gi.py.

H = wc a^dag a + wx Jz + i g wc G (a^dag - a) [+ g^2 wc G^2 if selfpol],  G = 2 Jx / sqrt(Ns),
collective coupling g held fixed as Ns grows. Ground state of the Dicke model lies in j=Ns/2.
"""
import numpy as np, argparse, logging
import scipy.sparse as sp
import scipy.sparse.linalg as sla

def spin_ops(j):
    m = np.arange(j, -j - 1, -1)
    jp = np.sqrt(j * (j + 1) - m[1:] * (m[1:] + 1))
    Jp = sp.diags(jp, 1, format="csr")
    Jx = (Jp + Jp.T) / 2
    Jz = sp.diags(m, 0, format="csr")
    return Jx, Jz

def bos(Nc):
    a = sp.diags(np.sqrt(np.arange(1, Nc)), 1, format="csr")
    return a, a.T.tocsr()

def ground(Ns, g, Nc, selfpol, wc=1.0, wx=1.0, k=2):
    j = Ns / 2
    Jx, Jz = spin_ops(j)
    a, ad = bos(Nc)
    Is, Ib = sp.identity(Jx.shape[0], format="csr"), sp.identity(Nc, format="csr")
    G = 2 * Jx / np.sqrt(Ns)
    H = wc * sp.kron(Is, ad @ a) + wx * sp.kron(Jz, Ib) + 1j * g * wc * sp.kron(G, ad - a)
    if selfpol:
        H = H + g**2 * wc * sp.kron(G @ G, Ib)
    H = H.tocsr()
    if H.shape[0] < 600:
        E, V = np.linalg.eigh(H.toarray())
        E, V = E[:k], V[:, :k]
    else:
        E, V = sla.eigsh(H, k=k, which="SA", tol=1e-11)
        o = np.argsort(E); E, V = E[o], V[:, o]
    psi = V[:, 0]
    G2 = sp.kron(G @ G, Ib)
    Q = float(np.real(psi.conj() @ (G2 @ psi)))
    n0 = float(np.real(psi.conj() @ (sp.kron(Is, ad @ a) @ psi)))
    return Q, n0, float(E[1] - E[0])

def converged(Ns, g, selfpol, Nc0):
    Q1 = ground(Ns, g, Nc0, selfpol)[0]
    Q2 = ground(Ns, g, int(Nc0 * 1.3), selfpol)[0]
    return Q2, abs(Q2 - Q1)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    log = logging.getLogger()
    if args.check:  # compare against full 2^Ns tensor-product code
        import dicke_gi as DG
        for Ns in (2, 3, 4):
            for sp_ in (True, False):
                H, a, ad, IS, Gm = DG.dicke_GI(Ns, 40, 1.0, 1.0, 0.8, sp_)
                psi = np.linalg.eigh(H)[1][:, 0]
                Gop = np.kron(Gm, np.eye(40))
                Qfull = float(np.real(psi.conj() @ Gop @ Gop @ psi))
                Qj = ground(Ns, 0.8, 40, sp_)[0]
                log.info(f"Ns={Ns} selfpol={sp_}: Q_full={Qfull:.10f} Q_spinj={Qj:.10f} diff={abs(Qfull-Qj):.1e}")


def mf_density(g, wc=1.0, wx=1.0):
    """Mean-field <Jx>^2/Ns^2 of the standard (D=0) model; zero below gc=sqrt(wx/wc)/2."""
    c = wx / (4 * wc * np.asarray(g, float)**2)
    return np.where(c < 1, (1 - np.minimum(c, 1)**2) / 4, 0.0)

def _q_task(t):
    Ns, g, sp_, Nc = t
    return ground(Ns, g, Nc, sp_)[0]

def make_fig(out="../figs/21_dicke_spinj_scaling.pdf"):
    import makefigs as M
    plt, CB = M.plt, M.CB
    Nss = (4, 8, 16, 32, 64); cols = [CB["blue"], CB["orange"], CB["green"], CB["purple"], CB["red"]]
    gs = np.linspace(0.1, 1.0, 19)
    fig, axs = plt.subplots(1, 2, figsize=(10.8, 4.0))
    # all (Ns, g, model) points are independent: evaluate them in parallel, largest first
    tasks = [(Ns, g, sp_, int(40 + 3 * Ns * (1 + 2 * g * g)) if not sp_ else int(40 + 1.5 * Ns * (1 + g * g)))
             for Ns in Nss for g in gs for sp_ in (False, True)]
    tasks.sort(key=lambda t: -t[0] * t[3])
    from concurrent.futures import ProcessPoolExecutor
    import os
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
        res = dict(zip([t[:3] for t in tasks], ex.map(_q_task, tasks)))
    for Ns, c in zip(Nss, cols):
        Qs = [res[(Ns, g, False)] for g in gs]
        Qg = [res[(Ns, g, True)] for g in gs]
        axs[0].plot(gs, np.array(Qs) / (4 * Ns), color=c, lw=1.4, label=fr"$N_s={Ns}$")
        axs[1].plot(gs, Qg, color=c, lw=1.4, label=fr"$N_s={Ns}$")
    gf = np.linspace(0.1, 1.0, 400)
    axs[0].plot(gf, mf_density(gf), "k--", lw=1.1, label="mean field")
    axs[0].axvline(0.5, color=CB["black"], lw=0.8, ls=":")
    axs[0].set_xlabel(r"coupling $g$"); axs[0].set_ylabel(r"$\langle\hat J_x^2\rangle/N_s^2$ (standard model)")
    axs[0].set_ylim(bottom=0); axs[0].legend(loc="upper left", fontsize=8)
    axs[1].plot(gf, 1 / np.sqrt(1 + gf**2), "k--", lw=1.1, label=r"$Q_\infty=\Sigma/R$")
    axs[1].set_xlabel(r"coupling $g$"); axs[1].set_ylabel(r"$Q=\langle G^2\rangle$ (gauge-invariant model)")
    axs[1].set_ylim(0.6, 1.02); axs[1].legend(loc="lower left", fontsize=8)
    fig.tight_layout(pad=0.6)
    with M.mpl.rc_context({"savefig.bbox": "standard"}):
        fig.savefig(out); fig.savefig(out.replace(".pdf", ".png"))
    print("wrote", out)
