"""Validate the Allen-Cahn and Cahn-Hilliard solvers and make the 2D results.

    python scripts/validate_phasefield.py          (~3 min, mostly the 2D runs)
    python scripts/validate_phasefield.py --quick  (skip the 2D runs, reuse runs/)

Model: f(c) = W c^2 (1-c)^2, gradient energy kappa |grad c|^2, W = kappa = L = M = 1,
dx = 0.5, dt = 0.01 (as in the original codes).

Figures:  docs/figures/fig3_allen_cahn.png, fig4_cahn_hilliard.png,
          fig5_microstructures.png, spinodal.gif, allen_cahn.gif
Data:     results/allen_cahn_*.csv, results/cahn_hilliard_*.csv, results/microstructure_*.npz
"""
import os
import sys

import numpy as np
from PIL import Image

from common import FIGS, PHASE, RESULTS, phasefield, plt, savefig, snapshots, write_csv

DX, DT = 0.5, 0.01
KAPPA, W, MOB = 1.0, 1.0, 1.0


def allen_cahn():
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.0))
    # (a) equilibrium interface: c = 1/2 [1 + tanh((x - x0) / (2 sqrt(kappa/W)))]
    nx = 256
    d = phasefield("ac", "step", nx, 1, DX, DT, 20000, 20000, "ac_tanh")
    c = snapshots(d, (nx,))[-1][1]
    x = np.arange(nx) * DX
    i = np.where((c[:-1] < 0.5) & (c[1:] >= 0.5))[0][0]
    x0 = x[i] + (0.5 - c[i]) / (c[i + 1] - c[i]) * DX
    xs = np.linspace(x0 - 12, x0 + 12, 400)
    exact = 0.5 * (1 + np.tanh((xs - x0) / (2 * np.sqrt(KAPPA / W))))
    win = np.abs(x - x0) < 12
    err = np.abs(c[win] - 0.5 * (1 + np.tanh((x[win] - x0) / 2))).max()
    ax[0].plot(xs - x0, exact, "-", color="#1c2833", label="exact (tanh)")
    ax[0].plot(x[win] - x0, c[win], "o", mfc="white", mec="#c0392b", label="phase field")
    ax[0].set_xlabel("distance from interface"); ax[0].set_ylabel("c")
    ax[0].set_title(f"(a) Interface profile (error {err:.0e})")
    ax[0].set_ylim(-0.05, 1.65)
    ax[0].set_yticks([0, 0.5, 1])
    ax[0].legend(loc="upper left", handlelength=1.6)
    write_csv("allen_cahn_interface.csv", ["x_minus_x0", "c_phase_field", "c_exact"],
              [(f"{a:.4f}", f"{b:.10f}", f"{0.5 * (1 + np.tanh(a / 2)):.10f}") for a, b in zip(x[win] - x0, c[win])])

    # (b) shrinking circle: R^2 = R0^2 - 4 L kappa t
    n, R0 = 256, 40.0
    d = phasefield("ac", "circle", n, n, DX, DT, 20000, 1000, "ac_circle", R0)
    t, R2 = [], []
    for s, f in snapshots(d, (n, n)):
        t.append(s * DT); R2.append((f > 0.5).sum() * DX * DX / np.pi)
    t, R2 = np.array(t), np.array(R2)
    k = np.polyfit(t[1:], R2[1:], 1)[0]
    tt = np.linspace(0, t[-1], 50)
    ax[1].plot(tt, R0 ** 2 - 4 * MOB * KAPPA * tt, "-", color="#1c2833", label="exact")
    ax[1].plot(t, R2, "o", mfc="white", mec="#c0392b", label="phase field")
    ax[1].set_xlabel("time t"); ax[1].set_ylabel("R²")
    ax[1].set_title(f"(b) Shrinking circle (error {abs(k + 4) / 4 * 100:.1f} %)")
    ax[1].legend()
    fig.tight_layout()
    savefig(fig, "fig3_allen_cahn.png")
    write_csv("allen_cahn_circle.csv", ["time", "R2_phase_field", "R2_exact"],
              [(f"{a:g}", f"{b:.4f}", f"{R0 ** 2 - 4 * a:.4f}") for a, b in zip(t, R2)])
    print(f"Allen-Cahn: interface max error {err:.2e}; circle dR2/dt = {k:.4f} (exact -4)")


def cahn_hilliard_linear(ax):
    """Growth rate of a small cosine perturbation around c = 0.5 (linear stability)."""
    nx, Lbox = 128, 128 * DX
    rows, ks, rates = [], [], []
    for m in range(1, 10):
        d = phasefield("ch", "mode", nx, 1, DX, DT, 2000, 100, f"ch_mode{m}", m)
        t, A = [], []
        for s, c in snapshots(d, (nx,)):
            t.append(s * DT); A.append(abs(np.fft.rfft(c)[m]) * 2 / nx)
        r = np.polyfit(t, np.log(A), 1)[0]
        k = 2 * np.pi * m / Lbox
        th = MOB * k * k * (-2 * W * (1 - 6 * 0.5 + 6 * 0.25) - 2 * KAPPA * k * k)
        ks.append(k); rates.append(r)
        rows.append((m, f"{k:.5f}", f"{r:.6f}", f"{th:.6f}", f"{abs(r - th) / abs(th) * 100:.2f}"))
    kk = np.linspace(0, 0.95, 200)
    ax.plot(kk, MOB * kk ** 2 * (1 - 2 * KAPPA * kk ** 2), "-", color="#1c2833",
            label="theory")
    ax.plot(ks, rates, "o", mfc="white", mec="#c0392b", label="phase field")
    ax.axhline(0, color="grey", lw=1.2)
    ax.axvline(1 / np.sqrt(2 * KAPPA), color="grey", ls=":", lw=1.5)
    ax.text(1 / np.sqrt(2 * KAPPA) + 0.01, 0.05, "critical k", fontsize=13.8, color="0.35")
    ax.set_xlabel("wave number k"); ax.set_ylabel("growth rate R(k)")
    ax.set_title("(a) Growth rate R(k)")
    ax.legend(loc="lower left")
    write_csv("cahn_hilliard_growth_rate.csv", ["mode", "k", "rate_phase_field", "rate_theory", "error_percent"], rows)
    worst = max(float(r[4]) for r in rows)
    print(f"Cahn-Hilliard linear: max growth-rate error {worst:.2f} %")
    return worst


def length_scale(c):
    n = c.shape[0]
    S = np.abs(np.fft.fft2(c - c.mean())) ** 2
    k = 2 * np.pi * np.fft.fftfreq(n, DX)
    K = np.sqrt(k[:, None] ** 2 + k[None, :] ** 2)
    S[0, 0] = 0
    return 2 * np.pi * S.sum() / (K * S).sum()


def two_d(run):
    n = 256
    if run:
        phasefield("ch", "random", n, n, DX, DT, 100000, 500, "ch_spinodal", 0.5)
        phasefield("ac", "random", n, n, DX, DT, 30000, 150, "ac_coarsening", 0.5)
    from common import RUNS
    ch = snapshots(os.path.join(RUNS, "ch_spinodal"), (n, n))
    ac = snapshots(os.path.join(RUNS, "ac_coarsening"), (n, n))
    return ch, ac


def cahn_hilliard_coarsening(ax, ch):
    t = np.array([s * DT for s, _ in ch])
    L = np.array([length_scale(c) for _, c in ch])
    mean = np.array([c.mean() for _, c in ch])
    sel = t >= 300
    p = np.polyfit(np.log(t[sel]), np.log(L[sel]), 1)[0]
    ax.loglog(t[4::4], L[4::4], "o", mfc="white", mec="#2471a3", label="phase field")
    tt = np.array([200, t[-1]])
    ax.loglog(tt, L[-1] * (tt / t[-1]) ** (1 / 3), "k--", lw=3.5, label="t^(1/3) theory")
    ax.set_yticks([15, 20, 25, 30]); ax.set_yticklabels(["15", "20", "25", "30"])
    ax.minorticks_off()
    ax.set_xlabel("time t"); ax.set_ylabel("domain size")
    ax.set_title(f"(b) Coarsening: exponent {p:.2f}")
    ax.legend(loc="upper left")
    write_csv("cahn_hilliard_coarsening.csv", ["time", "domain_size", "mean_c"],
              [(f"{a:g}", f"{b:.4f}", f"{m:.12f}") for a, b, m in zip(t, L, mean)])
    drift = abs(mean[-1] - mean[0])
    print(f"Cahn-Hilliard 2D: coarsening exponent {p:.3f} (t>300); mass drift {drift:.1e}")
    return p, drift


def microstructures(ch, ac):
    pick = lambda snaps, times: [min(snaps, key=lambda s: abs(s[0] * DT - T)) for T in times]
    rows = [("Cahn–Hilliard (conserved): spinodal decomposition", pick(ch, (80, 300, 1000))),
            ("Allen–Cahn (non-conserved): domain coarsening", pick(ac, (12, 30, 300)))]
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 8.8))
    for r, (title, snaps) in enumerate(rows):
        for a, (s, c) in zip(axes[r], snaps):
            im = a.imshow(c.T, origin="lower", cmap=PHASE, vmin=0, vmax=1, interpolation="bilinear")
            a.set_title(f"t = {s * DT:g}", fontsize=21)
            a.set_xticks([]); a.set_yticks([]); a.grid(False)
        axes[r][1].text(0.5, 1.2, title, transform=axes[r][1].transAxes, ha="center", fontsize=22)
    fig.subplots_adjust(hspace=0.36, wspace=0.05, right=0.99, left=0.01, bottom=0.14)
    cax = fig.add_axes([0.22, 0.055, 0.6, 0.028])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, 0.5, 1])
    cb.ax.tick_params(labelsize=19)
    fig.text(0.2, 0.069, "c", ha="right", va="center", fontsize=24, fontweight="bold")
    fig.savefig(os.path.join(FIGS, "fig5_microstructures.png"), dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("wrote docs/figures/fig5_microstructures.png")
    np.savez_compressed(os.path.join(RESULTS, "microstructure_snapshots.npz"),
                        note="c stored as uint8: c = value / 255",
                        ch_time=np.array([s * DT for s, _ in ch[::4]]),
                        ch_c=np.array([np.round(np.clip(c, 0, 1) * 255) for _, c in ch[::4]], np.uint8),
                        ac_time=np.array([s * DT for s, _ in ac[::4]]),
                        ac_c=np.array([np.round(np.clip(c, 0, 1) * 255) for _, c in ac[::4]], np.uint8))
    print("wrote results/microstructure_snapshots.npz")


def gif(snaps, name, nframes=100):
    first = next(k for k, (_, c) in enumerate(snaps) if c.std() > 0.02)
    idx = np.unique(np.round(np.geomspace(first, len(snaps) - 1, nframes)).astype(int))
    frames = []
    for st, c in [snaps[k] for k in idx]:
        fig, ax = plt.subplots(figsize=(4.0, 5.1))
        im = ax.imshow(c.T, origin="lower", cmap=PHASE, vmin=0, vmax=1, interpolation="bilinear")
        ax.set_title(f"t = {st * DT:g}", fontsize=22)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        fig.subplots_adjust(left=0.02, right=0.98, bottom=0.17, top=0.9)
        cax = fig.add_axes([0.15, 0.08, 0.7, 0.035])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, 0.5, 1])
        cb.ax.tick_params(labelsize=14)
        fig.text(0.13, 0.097, "c", ha="right", va="center", fontsize=17, fontweight="bold")
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
        plt.close(fig)
    pick = [frames[k] for k in np.linspace(0, len(frames) - 1, 6).astype(int)]
    w, h = pick[0].size
    mosaic = Image.new("RGB", (w * len(pick), h))
    for i, f in enumerate(pick):
        mosaic.paste(f, (i * w, 0))
    pal = mosaic.quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    out = os.path.join(FIGS, name)
    q[0].save(out, save_all=True, append_images=q[1:], duration=[90] * (len(q) - 1) + [1500], loop=0)
    print(f"wrote docs/figures/{name} ({os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    allen_cahn()
    ch, ac = two_d(run="--quick" not in sys.argv)
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.0))
    cahn_hilliard_linear(ax[0])
    cahn_hilliard_coarsening(ax[1], ch)
    fig.tight_layout()
    savefig(fig, "fig4_cahn_hilliard.png")
    microstructures(ch, ac)
    gif(ch, "spinodal.gif")
    gif(ac, "allen_cahn.gif")
