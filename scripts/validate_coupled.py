import glob
import os
import subprocess
import sys

import numpy as np
from PIL import Image
from scipy.optimize import brentq
from scipy.special import erfc, exp1

from common import BIN, FIGS, RUNS, plt, savefig, write_csv

SUPERSAT = [0.1, 0.2, 0.3, 0.4]
D = 2.0
DX, DT = 0.5, 0.05
RUN1D = dict(nx=16384, ny=1, nsteps=400000, nout=4000, r0=10.0)
RUN2D = dict(nx=1024, ny=1024, nsteps=30000, nout=1000, r0=10.0)
COLORS = ["#2166ac", "#67a9cf", "#ef8a62", "#b2182b"]
CMAP = plt.get_cmap("RdYlBu_r")


def lam_planar(om):
    return brentq(lambda l: np.sqrt(np.pi) * l / 2 * np.exp(l * l / 4) * erfc(l / 2) - om, 1e-9, 20)


def lam_cylinder(om):
    return brentq(lambda l: l * l / 4 * np.exp(l * l / 4) * exp1(l * l / 4) - om, 1e-9, 20)


def rundir(geom, om):
    return os.path.join(RUNS, f"coupled_{geom}_{om:.1f}")


def launch():
    procs = []
    for geom, p in (("1d", RUN1D), ("2d", RUN2D)):
        init = "slab" if geom == "1d" else "circle"
        for om in SUPERSAT:
            d = rundir(geom, om)
            last = os.path.join(d, f"p_{p['nsteps']:08d}.bin")
            if os.path.exists(last):
                continue
            os.makedirs(d, exist_ok=True)
            for f in glob.glob(os.path.join(d, "*.bin")):
                os.remove(f)
            args = [os.path.join(BIN, "coupled_ac_ch"), init, str(p["nx"]), str(p["ny"]), repr(DX),
                    repr(DT), str(p["nsteps"]), str(p["nout"]), d, repr(p["r0"]), repr(om)]
            procs.append(subprocess.Popen(args))
    for pr in procs:
        pr.wait()
        if pr.returncode:
            sys.exit(pr.returncode)


def frames(d, tag):
    return sorted(glob.glob(os.path.join(d, f"{tag}_*.bin")))


def step(f):
    return int(f[-12:-4])


def front_1d(p, nx):
    x = (np.arange(nx) + 0.5) * DX - 0.5 * nx * DX
    r = x > 0
    xr, pr = x[r], p[r]
    k = np.argmax(pr < 0.5)
    return xr[k - 1] + (0.5 - pr[k - 1]) * (xr[k] - xr[k - 1]) / (pr[k] - pr[k - 1])


def analyse_1d(om):
    d, nx = rundir("1d", om), RUN1D["nx"]
    t, X, mass = [], [], []
    for fp, fc in zip(frames(d, "p"), frames(d, "c")):
        t.append(step(fp) * DT)
        X.append(front_1d(np.fromfile(fp), nx))
        mass.append(np.fromfile(fc).mean())
    t, X, mass = map(np.array, (t, X, mass))
    s = np.sqrt(t)
    w = t >= 0.25 * t[-1]
    slope = np.polyfit(s[w], X[w], 1)[0]
    return t, X - RUN1D["r0"], slope / np.sqrt(D), np.abs(mass - mass[0]).max()


def analyse_2d(om):
    d, n = rundir("2d", om), RUN2D["nx"]
    t, R, mass = [], [], []
    for fp, fc in zip(frames(d, "p"), frames(d, "c")):
        p = np.fromfile(fp)
        t.append(step(fp) * DT)
        R.append(np.sqrt(np.clip(p, 0, 1).sum() * DX * DX / np.pi))
        mass.append(np.fromfile(fc).mean())
    t, R, mass = map(np.array, (t, R, mass))
    w = t >= 0.4 * t[-1]
    slope = np.polyfit(t[w], R[w] ** 2, 1)[0]
    return t, R, np.sqrt(slope / D), np.abs(mass - mass[0]).max()


def figure(r1, r2):
    fig, ax = plt.subplots(1, 3, figsize=(21, 6.4))
    for om, col in zip(SUPERSAT, COLORS):
        t, X, _, _ = r1[om]
        s = np.sqrt(D * t)
        ax[0].plot(s[::4], X[::4], "o", color=col, mfc="none")
        ax[0].plot(s, lam_planar(om) * s, color=col, label=f"Ω = {om:g}")
        t, R, _, _ = r2[om]
        ax[1].plot(D * t, R ** 2, "o", color=col, mfc="none")
        w = t >= 0.4 * t[-1]
        b = np.mean(R[w] ** 2 - lam_cylinder(om) ** 2 * D * t[w])
        ax[1].plot(D * t, b + lam_cylinder(om) ** 2 * D * t, color=col, label=f"Ω = {om:g}")
    ax[0].set_xlabel("√(Dt)"); ax[0].set_ylabel("interface advance  X − X₀")
    ax[0].set_title("flat precipitate (1D)")
    ax[1].set_xlabel("Dt"); ax[1].set_ylabel("R²")
    ax[1].set_title("circular precipitate (2D)")
    om_f = np.linspace(0.02, 0.45, 200)
    ax[2].plot(om_f, [lam_planar(o) for o in om_f], color="#1c2833", label="exact, flat")
    ax[2].plot(om_f, [lam_cylinder(o) for o in om_f], color="#1c2833", ls="--", label="exact, circular")
    ax[2].plot(SUPERSAT, [r1[o][2] for o in SUPERSAT], "o", color="#c0392b", ms=11, label="phase field, flat")
    ax[2].plot(SUPERSAT, [r2[o][2] for o in SUPERSAT], "s", color="#2471a3", ms=11, label="phase field, circular")
    ax[2].set_xlabel("supersaturation Ω"); ax[2].set_ylabel("growth constant λ")
    ax[2].set_title("growth constant")
    ax[0].legend(loc="upper left"); ax[2].legend(loc="upper left")
    for a, l in zip(ax, "abc"):
        a.text(-0.14, 1.04, f"({l})", transform=a.transAxes, fontsize=21, fontweight="bold")
    fig.tight_layout()
    savefig(fig, "fig6_coupled_growth.png")


def movie(half=230, size=300, gap=10, band=60, nframes=31):
    n = RUN2D["nx"]
    m = n // 2
    files = [frames(rundir("2d", om), "c") for om in SUPERSAT]
    width = len(SUPERSAT) * size + (len(SUPERSAT) - 1) * gap
    fig = plt.figure(figsize=(width / 100, band / 100), dpi=100)
    for i, om in enumerate(SUPERSAT):
        fig.text((i * (size + gap) + size / 2) / width, 0.45, f"Ω = {om:g}", ha="center",
                 va="center", fontsize=20, fontweight="bold")
    fig.canvas.draw()
    head = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
    plt.close(fig)
    imgs = []
    for k in range(nframes):
        canvas = Image.new("RGB", (width, size + band), "white")
        canvas.paste(head, (0, 0))
        for i, fl in enumerate(files):
            c = np.fromfile(fl[round(k * (len(fl) - 1) / (nframes - 1))]).reshape(n, n)
            c = c[m - half:m + half, m - half:m + half].T[::-1]
            rgb = (CMAP(np.clip(c, 0, 1))[..., :3] * 255).astype(np.uint8)
            canvas.paste(Image.fromarray(rgb).resize((size, size), Image.LANCZOS), (i * (size + gap), band))
        imgs.append(canvas)
    pal = imgs[-1].quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in imgs]
    out = os.path.join(FIGS, "coupled_growth.gif")
    q[0].save(out, save_all=True, append_images=q[1:], duration=[160] * (len(q) - 1) + [1800], loop=0)
    print("wrote", os.path.relpath(out, os.path.dirname(FIGS)))


if __name__ == "__main__":
    launch()
    r1 = {om: analyse_1d(om) for om in SUPERSAT}
    r2 = {om: analyse_2d(om) for om in SUPERSAT}
    rows = []
    for om in SUPERSAT:
        l1, l2 = lam_planar(om), lam_cylinder(om)
        rows.append([om, f"{l1:.4f}", f"{r1[om][2]:.4f}", f"{100 * (r1[om][2] / l1 - 1):+.2f}",
                     f"{l2:.4f}", f"{r2[om][2]:.4f}", f"{100 * (r2[om][2] / l2 - 1):+.2f}",
                     f"{max(r1[om][3], r2[om][3]):.1e}"])
        print(*rows[-1])
    write_csv("coupled_growth_constants.csv",
              ["supersaturation", "lambda_flat_exact", "lambda_flat_phasefield", "flat_error_percent",
               "lambda_circular_exact", "lambda_circular_phasefield", "circular_error_percent",
               "max_solute_drift"], rows)
    hist = []
    for om in SUPERSAT:
        t, X, _, _ = r1[om]
        hist += [["flat", om, f"{a:g}", f"{b:.5f}"] for a, b in zip(t, X)]
        t, R, _, _ = r2[om]
        hist += [["circular", om, f"{a:g}", f"{b:.5f}"] for a, b in zip(t, R)]
    write_csv("coupled_growth_history.csv", ["geometry", "supersaturation", "time",
                                             "interface_advance_or_radius"], hist)
    figure(r1, r2)
    movie()
