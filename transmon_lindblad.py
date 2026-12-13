#!/usr/bin/env python3
"""
Cavité–transmon multi-niveaux + contrôle optimal en système OUVERT (Lindblad).
Version harmonisée QuTiP 4/5 avec superopérateurs de Liouville pour GRAPE/CRAB,
contrôle multi-niveaux complet et vérification d'indices.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import json
import warnings
import time

import numpy as np
import matplotlib.pyplot as plt

try:
    import qutip
    from qutip import (
        tensor, qeye, destroy, basis, projection,
        mesolve, ptrace, wigner, Qobj,
        liouvillian, ket2dm, fidelity
    )
    QUTIP_MAJOR = int(qutip.__version__.split(".")[0])
except ImportError as exc:
    raise ImportError("QuTiP est requis → pip install qutip") from exc

try:
    import qutip_qtrl.pulseoptim as cpo
except ImportError:
    try:
        from qutip.control import pulseoptim as cpo
    except ImportError as exc:
        raise ImportError(
            "Module de contrôle optimal manquant → pip install qutip-qtrl"
        ) from exc


# ──────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Config:
    # Dimensions (garder dim_H <= 30 pour la rapidité du Liouvillien)
    N_c: int = 8
    N_t: int = 3

    # Paramètres dans le référentiel tournant (GHz ou rad/ns)
    w_c: float = 0.0
    w_t: float = 0.0
    g: float = 0.05
    anharm: float = -0.25

    # Dissipation (taux en GHz / rad/ns)
    kappa: float = 0.002
    gamma_1: float = 0.001
    gamma_phi: float = 0.0005

    # Contrôle optimal
    alg: str = "GRAPE"
    evo_time: float = 30.0
    n_tslots: int = 60
    amp_max: float = 0.5
    fid_err_targ: float = 1e-2
    max_iter: int = 150
    max_wall_time: float = 180.0
    init_pulse: str = "GAUSSIAN"

    # Cible et contrôle
    target: str = "fock1"
    multilevel_drive: bool = True

    # État initial
    cavity_init: int = 0
    transmon_init: int = 1

    # Visualisation & Export
    alpha_max: float = 3.5
    grid: int = 101
    wigner_method: str = "iterative"
    outdir: str = "output_oc_open"
    savefig: bool = True
    save_csv: bool = True
    show: bool = True


def parse_args() -> Config:
    ap = argparse.ArgumentParser(
        description="Contrôle optimal en système ouvert (cavité–transmon)"
    )
    ap.add_argument("--Nc", type=int, default=8)
    ap.add_argument("--Nt", type=int, default=3)
    ap.add_argument("--wc", type=float, default=0.0)
    ap.add_argument("--wt", type=float, default=0.0)
    ap.add_argument("--g", type=float, default=0.05)
    ap.add_argument("--anharm", type=float, default=-0.25)
    ap.add_argument("--kappa", type=float, default=0.002)
    ap.add_argument("--gamma1", type=float, default=0.001)
    ap.add_argument("--gammaphi", type=float, default=0.0005)

    ap.add_argument("--alg", choices=["GRAPE", "CRAB"], default="GRAPE")
    ap.add_argument("--tmax", type=float, default=30.0, dest="evo_time")
    ap.add_argument("--nt", type=int, default=60, dest="n_tslots")
    ap.add_argument("--amp-max", type=float, default=0.5)
    ap.add_argument("--fid-err", type=float, default=1e-2)
    ap.add_argument("--max-iter", type=int, default=150)
    ap.add_argument("--max-wall", type=float, default=180.0)
    ap.add_argument("--init-pulse", default="GAUSSIAN",
                    choices=["RND", "SINE", "LIN", "ZERO", "GAUSSIAN"])

    ap.add_argument("--target", default="fock1", choices=["fock1", "fock2", "swap"])
    ap.add_argument("--two-level-drive", action="store_true",
                    help="Restreindre le pilote au sous-espace {|0>, |1>} du transmon")
    ap.add_argument("--cavity-init", type=int, default=0)
    ap.add_argument("--transmon-init", type=int, default=1)

    ap.add_argument("--outdir", default="output_oc_open")
    ap.add_argument("--no-savefig", action="store_true")
    ap.add_argument("--no-csv", action="store_true")
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--alpha-max", type=float, default=3.5)
    ap.add_argument("--grid", type=int, default=101)

    a = ap.parse_args()
    return Config(
        N_c=a.Nc, N_t=a.Nt, w_c=a.wc, w_t=a.wt, g=a.g, anharm=a.anharm,
        kappa=a.kappa, gamma_1=a.gamma1, gamma_phi=a.gammaphi,
        alg=a.alg, evo_time=a.evo_time, n_tslots=a.n_tslots,
        amp_max=a.amp_max, fid_err_targ=a.fid_err,
        max_iter=a.max_iter, max_wall_time=a.max_wall,
        init_pulse=a.init_pulse, target=a.target,
        multilevel_drive=not a.two_level_drive,
        cavity_init=a.cavity_init, transmon_init=a.transmon_init,
        alpha_max=a.alpha_max, grid=a.grid, outdir=a.outdir,
        savefig=not a.no_savefig, save_csv=not a.no_csv,
        show=not a.no_show,
    )


def validate(cfg: Config) -> None:
    if cfg.N_c < 2 or cfg.N_t < 2:
        raise ValueError("N_c et N_t doivent être >= 2.")
    if not (0 <= cfg.cavity_init < cfg.N_c):
        raise ValueError(f"cavity_init={cfg.cavity_init} hors bornes [0, {cfg.N_c - 1}].")
    if not (0 <= cfg.transmon_init < cfg.N_t):
        raise ValueError(f"transmon_init={cfg.transmon_init} hors bornes [0, {cfg.N_t - 1}].")

    if cfg.target == "fock1" and cfg.N_c <= 1:
        raise ValueError("N_c doit être >= 2 pour target='fock1'.")
    if cfg.target == "fock2" and cfg.N_c <= 2:
        raise ValueError("N_c doit être >= 3 pour target='fock2'.")
    if cfg.target == "swap":
        if not (0 <= cfg.transmon_init < cfg.N_c and 0 <= cfg.cavity_init < cfg.N_t):
            raise ValueError(
                f"target='swap' impossible : transmon_init={cfg.transmon_init} doit être < N_c={cfg.N_c} "
                f"et cavity_init={cfg.cavity_init} doit être < N_t={cfg.N_t}."
            )

    if cfg.evo_time <= 0 or cfg.n_tslots <= 0:
        raise ValueError("evo_time et n_tslots doivent être strictement positifs.")
    if cfg.kappa < 0 or cfg.gamma_1 < 0 or cfg.gamma_phi < 0:
        raise ValueError("Les taux de dissipation doivent être positifs ou nuls.")

    dim = cfg.N_c * cfg.N_t
    if dim > 35:
        warnings.warn(
            f"Dim Hilbert = {dim} → Dim Liouville = {dim**2}. "
            "L'exponentiation matricielle sera coûteuse en temps de calcul."
        )


# ──────────────────────────────────────────────────────────────
# Opérateurs et Hamiltoniens
# ──────────────────────────────────────────────────────────────

def energies(cfg: Config) -> np.ndarray:
    return np.array([
        n * cfg.w_t + 0.5 * cfg.anharm * n * (n - 1)
        for n in range(cfg.N_t)
    ], dtype=float)


def build_ops(cfg: Config):
    a = tensor(destroy(cfg.N_c), qeye(cfg.N_t))
    n_cav = a.dag() * a
    proj = lambda i, j: tensor(qeye(cfg.N_c), projection(cfg.N_t, i, j))
    pop_ops = [proj(n, n) for n in range(cfg.N_t)]

    x01 = proj(0, 1) + proj(1, 0)
    y01 = -1j * (proj(0, 1) - proj(1, 0))
    z01 = proj(1, 1) - proj(0, 0)

    return a, n_cav, proj, pop_ops, (x01, y01, z01)


def build_hamiltonian_drift(cfg: Config, a, proj) -> Qobj:
    E = energies(cfg)
    H_t = sum(E[n] * proj(n, n) for n in range(cfg.N_t))
    H_c = cfg.w_c * (a.dag() * a)
    H_int = sum(
        cfg.g * np.sqrt(n + 1) * (a.dag() * proj(n, n + 1) + a * proj(n + 1, n))
        for n in range(cfg.N_t - 1)
    )
    return H_c + H_t + H_int


def build_control_ops(cfg: Config, a, proj) -> list[Qobj]:
    if cfg.multilevel_drive:
        # Pilote capacitif réaliste couplant toutes les transitions adjacentes avec poids sqrt(n+1)
        b_t = tensor(qeye(cfg.N_c), destroy(cfg.N_t))
        H_x = b_t + b_t.dag()
        H_y = -1j * (b_t - b_t.dag())
    else:
        H_x = proj(0, 1) + proj(1, 0)
        H_y = -1j * (proj(0, 1) - proj(1, 0))
    return [H_x, H_y]


def build_collapse_ops(cfg: Config, a, proj) -> list[Qobj]:
    c_ops = []
    if cfg.kappa > 0:
        c_ops.append(np.sqrt(cfg.kappa) * a)
    if cfg.gamma_1 > 0:
        for n in range(1, cfg.N_t):
            c_ops.append(np.sqrt(cfg.gamma_1 * n) * proj(n - 1, n))
    if cfg.gamma_phi > 0:
        Nop = sum(n * proj(n, n) for n in range(cfg.N_t))
        c_ops.append(np.sqrt(2 * cfg.gamma_phi) * Nop)
    return c_ops


def initial_state(cfg: Config) -> Qobj:
    return tensor(basis(cfg.N_c, cfg.cavity_init),
                  basis(cfg.N_t, cfg.transmon_init))


def target_state(cfg: Config) -> Qobj:
    if cfg.target == "fock1":
        return tensor(basis(cfg.N_c, 1), basis(cfg.N_t, 0))
    elif cfg.target == "fock2":
        return tensor(basis(cfg.N_c, 2), basis(cfg.N_t, 0))
    elif cfg.target == "swap":
        return tensor(basis(cfg.N_c, cfg.transmon_init),
                      basis(cfg.N_t, cfg.cavity_init))
    raise ValueError(f"Cible inconnue : {cfg.target}")


# ──────────────────────────────────────────────────────────────
# Optimisation en système ouvert avec Liouvilliens
# ──────────────────────────────────────────────────────────────

def run_optimal_control_open(cfg: Config):
    validate(cfg)

    a, n_cav, proj, pop_ops, op01 = build_ops(cfg)
    H_d = build_hamiltonian_drift(cfg, a, proj)
    H_c_list = build_control_ops(cfg, a, proj)
    c_ops = build_collapse_ops(cfg, a, proj)

    psi0 = initial_state(cfg)
    psi_targ = target_state(cfg)

    rho0 = ket2dm(psi0)
    rho_targ = ket2dm(psi_targ)

    L_drift = liouvillian(H_d, c_ops)
    L_ctrls = [liouvillian(Hc, []) for Hc in H_c_list]

    print("=" * 65)
    print(f"Optimisation OUVERTE ({cfg.alg}) | QuTiP {qutip.__version__}")
    print(f"  Durée = {cfg.evo_time} ns  |  Créneaux = {cfg.n_tslots}")
    print(f"  Dim Hilbert = {cfg.N_c * cfg.N_t} | Dim Liouville = {(cfg.N_c * cfg.N_t)**2}")
    print(f"  Cible = {cfg.target} | Drive multi-niveaux = {cfg.multilevel_drive}")
    print(f"  κ={cfg.kappa}, γ1={cfg.gamma_1}, γφ={cfg.gamma_phi}")
    print("=" * 65)

    t0 = time.time()

    result = cpo.optimize_pulse(
        drift=L_drift,
        ctrls=L_ctrls,
        initial=rho0,
        target=rho_targ,
        num_tslots=cfg.n_tslots,
        evo_time=cfg.evo_time,
        fid_err_targ=cfg.fid_err_targ,
        max_iter=cfg.max_iter,
        max_wall_time=cfg.max_wall_time,
        amp_lbound=-cfg.amp_max,
        amp_ubound=cfg.amp_max,
        alg=cfg.alg,
        init_pulse_type=cfg.init_pulse,
        dyn_type="GEN_MAT",
        prop_type="DEF",
        fid_type="TRACEDIFF",
        gen_stats=False,
    )

    elapsed = time.time() - t0
    print(f"\n── Fin de l'optimisation en {elapsed:.2f} s ──")
    print(f"Erreur d'infidélité (TRACEDIFF) : {result.fid_err:.4e}")
    print(f"Raison d'arrêt                  : {result.termination_reason}")

    return {
        "cfg": cfg,
        "H_d": H_d,
        "H_c": H_c_list,
        "c_ops": c_ops,
        "rho0": rho0,
        "rho_targ": rho_targ,
        "result_oc": result,
        "elapsed_s": elapsed,
        "a": a,
        "n_cav": n_cav,
        "proj": proj,
        "pop_ops": pop_ops,
        "op01": op01,
    }


# ──────────────────────────────────────────────────────────────
# Vérification et Simulation
# ──────────────────────────────────────────────────────────────

def verify_pulse(data: dict):
    cfg = data["cfg"]
    result_oc = data["result_oc"]
    H_d = data["H_d"]
    H_c = data["H_c"]
    c_ops = data["c_ops"]
    rho0 = data["rho0"]

    tlist = np.asarray(result_oc.time, dtype=float)
    amps = np.asarray(result_oc.final_amps, dtype=float)
    if amps.ndim == 1:
        amps = amps[:, None]

    n_slots = amps.shape[0]
    if len(tlist) == n_slots + 1:
        t_pulse = tlist[:-1]
    elif len(tlist) == n_slots:
        t_pulse = tlist
        tlist = np.append(tlist, cfg.evo_time)
    else:
        raise ValueError(f"Incohérence temporelle : len(tlist)={len(tlist)}, amps.shape={amps.shape}")

    def H_td(t, args=None):
        if t >= tlist[-1]:
            idx = n_slots - 1
        else:
            idx = int(np.searchsorted(tlist, t, side="right") - 1)
        idx = max(0, min(idx, n_slots - 1))
        H = H_d
        for k, Hc in enumerate(H_c):
            H = H + float(amps[idx, k]) * Hc
        return H

    e_ops = [data["n_cav"]] + data["pop_ops"]

    print("\nSimulation mesolve avec le pulse optimisé...")
    if QUTIP_MAJOR >= 5:
        solver_opts = {"store_states": True, "nsteps": 5000}
    else:
        from qutip import Options
        solver_opts = Options(store_states=True, nsteps=5000)

    res = mesolve(
        H_td, rho0, tlist,
        c_ops=c_ops,
        e_ops=e_ops,
        options=solver_opts
    )

    rho_final = res.states[-1]
    fid_uhl = float(fidelity(rho_final, data["rho_targ"]))
    trace_final = float(np.real(rho_final.tr()))
    purity_final = float(np.real((rho_final * rho_final).tr()))

    print(f"Fidélité de Uhlmann finale : {fid_uhl:.5f}")
    print(f"Trace finale               : {trace_final:.8f}")
    print(f"Pureté finale              : {purity_final:.5f}")

    rho_cavity = ptrace(rho_final, 0)
    xvec = np.linspace(-cfg.alpha_max, cfg.alpha_max, cfg.grid)
    W = wigner(rho_cavity, xvec, xvec, method=cfg.wigner_method)

    return {
        **data,
        "tlist": tlist,
        "t_pulse": t_pulse,
        "amps": amps,
        "res_open": res,
        "fid_uhlmann": fid_uhl,
        "trace_final": trace_final,
        "purity_final": purity_final,
        "rho_cavity": rho_cavity,
        "xvec": xvec,
        "W": W,
    }


# ──────────────────────────────────────────────────────────────
# Affichage & Sauvegarde
# ──────────────────────────────────────────────────────────────

def plot_results(data: dict):
    cfg = data["cfg"]
    tlist = data["tlist"]
    t_pulse = data["t_pulse"]
    amps = data["amps"]
    res = data["res_open"]
    xvec = data["xvec"]
    W = data["W"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].step(t_pulse, amps[:, 0], where="post", lw=2, label=r"$u_x(t)$ (I)")
    if amps.shape[1] > 1:
        axes[0, 0].step(t_pulse, amps[:, 1], where="post", lw=2, label=r"$u_y(t)$ (Q)", linestyle="--")
    axes[0, 0].set_title(f"Impulsion optimale ({cfg.alg})")
    axes[0, 0].set_xlabel("Temps (ns)")
    axes[0, 0].set_ylabel("Amplitude")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()

    axes[0, 1].plot(tlist, np.real(res.expect[0]), lw=2, color="#2980b9")
    axes[0, 1].set_title(r"Nombre moyen de photons $\langle n \rangle$")
    axes[0, 1].set_xlabel("Temps (ns)")
    axes[0, 1].set_ylabel(r"$\langle a^\dagger a \rangle$")
    axes[0, 1].grid(True, alpha=0.3)

    for i in range(cfg.N_t):
        axes[1, 0].plot(tlist, np.real(res.expect[1 + i]), lw=2, label=f"$|{i}\\rangle$")
    axes[1, 0].set_title("Populations du transmon")
    axes[1, 0].set_xlabel("Temps (ns)")
    axes[1, 0].set_ylabel("Population")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    vmax = max(float(np.max(np.abs(W))), 1e-12)
    cont = axes[1, 1].contourf(xvec, xvec, W, 120, cmap="RdBu_r",
                               vmin=-vmax, vmax=vmax)
    axes[1, 1].set_title(r"Quasi-probabilité de Wigner $W(x, p)$")
    axes[1, 1].set_xlabel("x")
    axes[1, 1].set_ylabel("p")
    fig.colorbar(cont, ax=axes[1, 1], shrink=0.85)

    fid = data["fid_uhlmann"]
    fig.suptitle(
        f"Contrôle optimal ouvert ({cfg.alg}) | Fidélité = {fid:.4f} | Cible = {cfg.target}",
        fontsize=13, y=0.99
    )
    fig.tight_layout()
    return fig


def export_data(data: dict, fig):
    cfg = data["cfg"]
    outdir = Path(cfg.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if cfg.save_csv:
        np.savetxt(
            outdir / "optimal_pulse.csv",
            np.column_stack([data["t_pulse"], data["amps"]]),
            delimiter=",",
            header="t," + ",".join(f"u{k}" for k in range(data["amps"].shape[1])),
            comments=""
        )
        np.savetxt(outdir / "wigner.csv", data["W"], delimiter=",")

    summary = {
        "qutip_version": qutip.__version__,
        "alg": cfg.alg,
        "target": cfg.target,
        "multilevel_drive": cfg.multilevel_drive,
        "evo_time_ns": cfg.evo_time,
        "n_tslots": cfg.n_tslots,
        "fid_err_tracediff": float(data["result_oc"].fid_err),
        "fid_uhlmann": data["fid_uhlmann"],
        "trace_final": data["trace_final"],
        "purity_final": data["purity_final"],
        "elapsed_s": data["elapsed_s"],
        "termination_reason": str(data["result_oc"].termination_reason),
    }
    with open(outdir / "summary_oc_open.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if cfg.savefig:
        fig.savefig(outdir / "oc_open_results.png", dpi=220, bbox_inches="tight")
        print(f"Résultats sauvegardés dans : {outdir.resolve()}")


def main():
    cfg = parse_args()
    data = run_optimal_control_open(cfg)
    data = verify_pulse(data)
    fig = plot_results(data)
    export_data(data, fig)

    if cfg.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
