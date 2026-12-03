"""Validate the four 1D diffusion schemes against exact solutions.

    python scripts/validate_diffusion.py      (~20 s)

Figures:  docs/figures/fig1_diffusion_profiles.png, fig2_diffusion_convergence.png
Data:     results/diffusion_*.csv
"""
import os
import tempfile

import numpy as np

from common import COLORS, LABELS, diffusion, plt, savefig, write_csv

D = 1.0
tmp = tempfile.mkdtemp()


def profiles():
    """(a) carburization vs erfc, (b) sine decay vs exact, (c) explicit stability limit."""
    fig, ax = plt.subplots(1, 3, figsize=(14.5, 5.4))
    rows = []
    # (a) carburization: nx=200, dx=0.5, dt=0.1 (alpha=0.4)
    for t in (10, 100, 400):
        for m, ls in (("explicit", "-"), ("implicit", "--"), ("cn", ":")):
            err, x, cn, ce = diffusion(m, "carburize", 200, 0.5, 0.1, t, D, f"{tmp}/p.txt")
            rows.append(("carburize", m, t, f"{err:.3e}"))
            ax[0].plot(x, cn, ls, color=COLORS[m],
                       label=LABELS[m] if t == 10 else None)
        ax[0].plot(x[::10], ce[::10], "o", mfc="white", mec=COLORS["exact"],
                   label="exact (erfc)" if t == 10 else None)
    ax[0].set_xlim(0, 60)
    ax[0].set_title("(a) Carburization, t = 10, 100, 400")
    ax[0].set_xlabel("x"); ax[0].set_ylabel("c")
    ax[0].legend(loc="upper right")

    # (b) sine decay, periodic: nx=128, dx=0.5, dt=0.05
    for t, ls in ((0, "-"), (20, "--"), (60, ":")):
        for m in ("explicit", "implicit", "cn", "spectral"):
            err, x, cn, ce = diffusion(m, "sine", 128, 0.5, 0.05, t, 0.5, f"{tmp}/p.txt")
            if t:
                rows.append(("sine", m, t, f"{err:.3e}"))
        ax[1].plot(x, cn, ls, color=COLORS["spectral"], label=f"t = {t}")
        ax[1].plot(x[::4], ce[::4], "o", mfc="white", mec=COLORS["exact"],
                   label="exact" if t == 60 else None)
    ax[1].set_xlim(0, 32); ax[1].set_ylim(-0.05, 1.55)
    ax[1].set_title("(b) Decay of a sine wave")
    ax[1].set_xlabel("x"); ax[1].set_ylabel("c")
    ax[1].legend(ncol=2, loc="upper center", columnspacing=1.0)

    # (c) explicit stability limit alpha = D dt / dx^2 = 1/2
    for dt, col, lw in ((0.126, COLORS["explicit"], 1.6), (0.124, COLORS["cn"], 4.0)):
        a = D * dt / 0.25
        err, x, cn, ce = diffusion("explicit", "carburize", 200, 0.5, dt, 60, D, f"{tmp}/p.txt")
        ax[2].plot(x, cn, "-", lw=lw, color=col, label=f"α = {a:.3f} ({'stable' if a < 0.5 else 'unstable'})")
    ax[2].plot(x[::7], ce[::7], "o", mfc="white", mec=COLORS["exact"], label="exact")
    ax[2].set_xlim(0, 60); ax[2].set_ylim(-0.6, 1.9)
    ax[2].set_title("(c) Explicit stability")
    ax[2].set_xlabel("x"); ax[2].set_ylabel("c")
    ax[2].legend(loc="upper right")
    fig.tight_layout()
    savefig(fig, "fig1_diffusion_profiles.png")
    write_csv("diffusion_profile_errors.csv", ["problem", "method", "time", "max_abs_error"], rows)

    stab = []
    for dt in (0.11, 0.12, 0.124, 0.126, 0.13, 0.14):
        err, *_ = diffusion("explicit", "carburize", 200, 0.5, dt, 100, D)
        stab.append((f"{D * dt / 0.25:.3f}", f"{err:.3e}"))
    for m in ("implicit", "cn"):
        err, *_ = diffusion(m, "carburize", 200, 0.5, 2.0, 100, D)
        stab.append((f"{m} alpha=8", f"{err:.3e}"))
    write_csv("diffusion_stability.csv", ["alpha (explicit unless noted)", "max_abs_error_t100"], stab)


def convergence():
    """Error vs grid spacing (space) and vs time step (time) on the sine problem."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 6.2))
    rows = []
    Ds, T, Lbox = 0.5, 20.0, 64.0
    # space: dt = 0.2 dx^2 / D, so time error is negligible for explicit/CN
    dxs = [2.0, 1.0, 0.5, 0.25, 0.125]
    for m in ("explicit", "implicit", "cn"):
        errs = []
        for dx in dxs:
            dt = 0.2 * dx * dx / Ds
            err, *_ = diffusion(m, "sine", int(Lbox / dx), dx, dt, T, Ds)
            errs.append(err); rows.append(("space", m, dx, dt, f"{err:.3e}"))
        ax[0].loglog(dxs, errs, "o-", color=COLORS[m], label=LABELS[m])
    ref = np.array(dxs)
    ax[0].loglog(ref, 3e-5 * ref ** 2, "k--", lw=2, label="slope 2")
    ax[0].set_xticks(dxs); ax[0].set_xticklabels([f"{d:g}" for d in dxs])
    ax[0].minorticks_off()
    ax[0].set_xlabel("grid spacing Δx"); ax[0].set_ylabel("max error")
    ax[0].set_title("(a) Space: 2nd order")
    ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    # time: very fine grid (dx = 1/64) so the spatial error stays below the time error
    dts = [4.0, 2.0, 1.0, 0.5, 0.25]
    for m, ls, mk in (("implicit", "-", "o"), ("spectral", "--", "s"), ("cn", "-", "o")):
        errs = []
        for dt in dts:
            err, *_ = diffusion(m, "sine", 4096, 1 / 64, dt, T, Ds)
            errs.append(err); rows.append(("time", m, 1 / 64, dt, f"{err:.3e}"))
        ax[1].loglog(dts, errs, ls, marker=mk, color=COLORS[m],
                     mfc="white" if m == "spectral" else COLORS[m],
                     label=LABELS[m] + (" (= implicit)" if m == "spectral" else ""))
    ref = np.array(dts)
    ax[1].loglog(ref, 1.0e-3 * ref, "k--", lw=2, label="slope 1")
    ax[1].loglog(ref, 2.0e-6 * ref ** 2, "k:", lw=2.4, label="slope 2")
    ax[1].set_xticks(dts); ax[1].set_xticklabels([f"{d:g}" for d in dts])
    ax[1].minorticks_off()
    ax[1].set_xlabel("time step Δt"); ax[1].set_ylabel("max error")
    ax[1].set_title("(b) Time: 1st and 2nd order")
    ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    fig.tight_layout()
    savefig(fig, "fig2_diffusion_convergence.png")
    write_csv("diffusion_convergence.csv", ["study", "method", "dx", "dt", "max_abs_error"], rows)
    # observed orders
    for study, key in (("space", 2), ("time", 3)):
        for m in ("explicit", "implicit", "cn", "spectral"):
            r = [(float(x[key]), float(x[4])) for x in rows if x[0] == study and x[1] == m]
            if len(r) > 2:
                h, e = map(np.array, zip(*r))
                print(f"{study:5s} {m:9s} observed order {np.polyfit(np.log(h), np.log(e), 1)[0]:.2f}")


if __name__ == "__main__":
    profiles()
    convergence()
