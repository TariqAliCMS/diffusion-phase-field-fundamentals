import glob
import os
import subprocess
import sys

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import brentq
from scipy.special import erfc, exp1

from common import BIN, FIGS, RUNS, plt, savefig, write_csv

SUPERSAT = [0.1, 0.2, 0.3, 0.4]
D = 2.0
DX, DT = 0.5, 0.05
RUN1D = dict(nx=16384, ny=1, nsteps=400000, nout=4000, r0=10.0)
RUN2D = dict(nx=1024, ny=1024, nsteps=30000, nout=1000, r0=10.0)
NOISE = [0.5, 0.45]
RUNN = dict(nx=512, ny=512, nsteps=100000, nout=500, noise=0.05)
EARLY = dict(nsteps=200, nout=5)
COLORS = ["#2166ac", "#67a9cf", "#ef8a62", "#b2182b"]
CMAP = plt.get_cmap("RdYlBu_r")
PHASE = matplotlib.colors.LinearSegmentedColormap.from_list(
    "phase", [(0.0, "#ffd21f"), (0.5, "#000000"), (1.0, "#c0141e")])
try:
    FONT = ImageFont.truetype("DejaVuSans-Bold.ttf", 22)
except OSError:
    FONT = ImageFont.load_default()


def lam_planar(om):
    return brentq(lambda l: np.sqrt(np.pi) * l / 2 * np.exp(l * l / 4) * erfc(l / 2) - om, 1e-9, 20)


def lam_cylinder(om):
    return brentq(lambda l: l * l / 4 * np.exp(l * l / 4) * exp1(l * l / 4) - om, 1e-9, 20)


def rundir(geom, om):
    return os.path.join(RUNS, f"coupled_{geom}_{om:g}" if geom == "random" else f"coupled_{geom}_{om:.1f}")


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
    for cb in NOISE:
        d = rundir("random", cb)
        os.makedirs(d, exist_ok=True)
        if os.path.exists(os.path.join(d, f"p_{RUNN['nsteps']:08d}.bin")):
            args = None
        else:
            args = [os.path.join(BIN, "coupled_ac_ch"), "random", str(RUNN["nx"]), str(RUNN["ny"]), repr(DX),
                    repr(DT), str(RUNN["nsteps"]), str(RUNN["nout"]), d, repr(RUNN["noise"]), repr(cb)]
        if args:
            procs.append(subprocess.Popen(args))
        de = d + "_early"
        if not os.path.exists(os.path.join(de, f"p_{EARLY['nsteps']:08d}.bin")):
            os.makedirs(de, exist_ok=True)
            args = [os.path.join(BIN, "coupled_ac_ch"), "random", str(RUNN["nx"]), str(RUNN["ny"]), repr(DX),
                    repr(DT), str(EARLY["nsteps"]), str(EARLY["nout"]), de, repr(RUNN["noise"]), repr(cb)]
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


def movie(half=230, size=300, gap=10, band=60, foot=78, nframes=31):
    n = RUN2D["nx"]
    m = n // 2
    files = [frames(rundir("2d", om), "p") for om in SUPERSAT]
    width = len(SUPERSAT) * size + (len(SUPERSAT) - 1) * gap
    fig = plt.figure(figsize=(width / 100, band / 100), dpi=100)
    for i, om in enumerate(SUPERSAT):
        fig.text((i * (size + gap) + size / 2) / width, 0.45, f"Ω = {om:g}", ha="center",
                 va="center", fontsize=20, fontweight="bold")
    fig.canvas.draw()
    head = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
    plt.close(fig)
    fig = plt.figure(figsize=(width / 100, foot / 100), dpi=100)
    cax = fig.add_axes([0.3, 0.55, 0.4, 0.25])
    cbar = fig.colorbar(matplotlib.cm.ScalarMappable(cmap=PHASE), cax=cax, orientation="horizontal",
                        ticks=[0, 0.5, 1])
    cbar.ax.set_xticklabels(["0  matrix", "0.5  interface", "1  precipitate"], fontsize=15)
    cbar.outline.set_linewidth(1.2)
    fig.text(0.285, 0.66, "φ", ha="right", va="center", fontsize=20, fontweight="bold")
    fig.canvas.draw()
    legend = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
    plt.close(fig)
    imgs = []
    for k in range(nframes):
        canvas = Image.new("RGB", (width, band + size + foot), "white")
        canvas.paste(head, (0, 0))
        canvas.paste(legend, (0, band + size))
        for i, fl in enumerate(files):
            c = np.fromfile(fl[round(k * (len(fl) - 1) / (nframes - 1))]).reshape(n, n)
            c = c[m - half:m + half, m - half:m + half].T[::-1]
            rgb = (PHASE(np.clip(c, 0, 1))[..., :3] * 255).astype(np.uint8)
            canvas.paste(Image.fromarray(rgb).resize((size, size), Image.LANCZOS), (i * (size + gap), band))
        imgs.append(canvas)
    pal = imgs[-1].quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in imgs]
    out = os.path.join(FIGS, "precipitate_growth_phase.gif")
    q[0].save(out, save_all=True, append_images=q[1:], duration=[160] * (len(q) - 1) + [1800], loop=0)
    print("wrote", os.path.relpath(out, os.path.dirname(FIGS)))


def length_scale(c):
    n = c.shape[0]
    S = np.abs(np.fft.fft2(c - c.mean())) ** 2
    k = 2 * np.pi * np.fft.fftfreq(n, DX)
    K = np.sqrt(k[:, None] ** 2 + k[None, :] ** 2)
    S[0, 0] = 0
    return 2 * np.pi * S.sum() / (K * S).sum()


def analyse_noise(cb):
    d, n = rundir("random", cb), RUNN["nx"]
    t, L, frac, mass = [], [], [], []
    for fp, fc in zip(frames(d, "p"), frames(d, "c")):
        c = np.fromfile(fc).reshape(n, n)
        t.append(step(fp) * DT)
        L.append(length_scale(c))
        frac.append(np.clip(np.fromfile(fp), 0, 1).mean())
        mass.append(c.mean())
    t, L, frac, mass = map(np.array, (t, L, frac, mass))
    w = t >= 500
    expo = np.polyfit(np.log(t[w]), np.log(L[w]), 1)[0]
    return t, L, frac, expo, np.abs(mass - mass[0]).max()


def noise_frames(cb, tag="c"):
    early = [f for f in frames(rundir("random", cb) + "_early", tag)]
    t_early = step(early[-1])
    return early + [f for f in frames(rundir("random", cb), tag) if step(f) > t_early]


def noise_snapshots(times=(0, 4, 200, 5000)):
    n = RUNN["nx"]
    fig, ax = plt.subplots(len(NOISE), len(times), figsize=(4.3 * len(times), 4.6 * len(NOISE) + 1.4))
    for r, cb in enumerate(NOISE):
        fl = noise_frames(cb, "p")
        for k, T in enumerate(times):
            f = min(fl, key=lambda x: abs(step(x) * DT - T))
            T = step(f) * DT
            im = ax[r, k].imshow(np.fromfile(f).reshape(n, n).T, origin="lower", cmap=PHASE, vmin=0, vmax=1)
            ax[r, k].set_xticks([]); ax[r, k].set_yticks([]); ax[r, k].grid(False)
            ax[r, k].set_title(("initial noise" if T == 0 else f"t = {T:g}"), fontsize=21)
        ax[r, 0].set_ylabel(f"c̄ = {cb:g}", fontsize=23, fontweight="bold")
    fig.subplots_adjust(left=0.05, right=0.99, wspace=0.05, hspace=0.18, top=0.95, bottom=0.13)
    cax = fig.add_axes([0.27, 0.055, 0.5, 0.028])
    cb_ = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, 0.5, 1])
    cb_.ax.set_xticklabels(["0  matrix", "0.5  interface", "1  precipitate"], fontsize=20)
    fig.text(0.255, 0.069, "φ", ha="right", va="center", fontsize=26, fontweight="bold")
    savefig(fig, "fig7_coupled_noise.png")


def noise_kinetics(res):
    fig, ax = plt.subplots(1, 2, figsize=(15, 6.2))
    for cb, col in zip(NOISE, ["#b2182b", "#2166ac"]):
        t, L, frac, expo, _ = res[cb]
        w = t > 0
        ax[0].loglog(t[w], L[w], color=col, label=f"c̄ = {cb:g}")
        ax[1].semilogx(t[w], frac[w], color=col, label=f"c̄ = {cb:g}")
        ax[1].axhline(cb, color=col, ls=":", lw=2.4)
    ax[0].set_xlabel("time t"); ax[0].set_ylabel("domain size")
    ax[0].set_title("(a) domain size")
    ax[0].minorticks_off()
    ax[0].set_yticks([10, 20, 40, 60]); ax[0].set_yticklabels(["10", "20", "40", "60"])
    ax[0].legend(loc="upper left")
    ax[1].set_xlabel("time t"); ax[1].set_ylabel("precipitate fraction ⟨φ⟩")
    ax[1].set_title("(b) precipitate fraction, dotted: lever rule")
    ax[1].set_ylim(0.3, 0.6); ax[1].legend(loc="upper right")
    fig.tight_layout()
    savefig(fig, "fig8_coupled_noise_kinetics.png")


def noise_movie(size=360, gap=10, band=60, foot=78, nframes=50):
    n = RUNN["nx"]
    files = [noise_frames(cb, "p") for cb in NOISE]
    width = len(NOISE) * size + (len(NOISE) - 1) * gap
    fig = plt.figure(figsize=(width / 100, band / 100), dpi=100)
    for i, cb in enumerate(NOISE):
        fig.text((i * (size + gap) + size / 2) / width, 0.45, f"c̄ = {cb:g}", ha="center",
                 va="center", fontsize=20, fontweight="bold")
    fig.canvas.draw()
    head = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
    plt.close(fig)
    def bar(cmap):
        fig = plt.figure(figsize=(width / 100, foot / 100), dpi=100)
        cax = fig.add_axes([0.2, 0.55, 0.6, 0.25])
        cbar = fig.colorbar(matplotlib.cm.ScalarMappable(cmap=cmap), cax=cax, orientation="horizontal",
                            ticks=[0, 0.5, 1])
        cbar.ax.set_xticklabels(["0  matrix", "0.5  interface", "1  precipitate"], fontsize=15)
        cbar.outline.set_linewidth(1.2)
        fig.text(0.18, 0.66, "φ", ha="right", va="center", fontsize=20, fontweight="bold")
        fig.canvas.draw()
        img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
        plt.close(fig)
        return img
    legends = {id(CMAP): bar(CMAP), id(PHASE): bar(PHASE)}
    tt = np.array([step(f) * DT for f in files[0]])
    targets = np.concatenate([[0], np.geomspace(0.5, tt[-1], nframes - 1)])
    idx = sorted({int(np.argmin(np.abs(tt - T))) for T in targets})
    imgs = []
    for k in idx:
        cmap = PHASE
        canvas = Image.new("RGB", (width, band + size + foot), "white")
        canvas.paste(head, (0, 0))
        canvas.paste(legends[id(cmap)], (0, band + size))
        for i, fl in enumerate(files):
            c = np.fromfile(fl[k]).reshape(n, n).T[::-1]
            rgb = (cmap(np.clip(c, 0, 1))[..., :3] * 255).astype(np.uint8)
            canvas.paste(Image.fromarray(rgb).resize((size, size), Image.LANCZOS), (i * (size + gap), band))
        ImageDraw.Draw(canvas).text((width - 4, band + size + 4), f"t = {tt[k]:g}", fill="black",
                                    anchor="rt", font=FONT)
        imgs.append(canvas)
    pick = [imgs[j] for j in np.linspace(0, len(imgs) - 2, 6).astype(int)]
    mosaic = Image.new("RGB", (width * len(pick), imgs[0].size[1]))
    for j, im in enumerate(pick):
        mosaic.paste(im, (j * width, 0))
    pal = mosaic.quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in imgs[:-1]]
    q.append(imgs[-1].quantize(colors=255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    out = os.path.join(FIGS, "coupled_noise.gif")
    q[0].save(out, save_all=True, append_images=q[1:], duration=[160] * (len(q) - 2) + [1200, 2500], loop=0)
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
    rn = {cb: analyse_noise(cb) for cb in NOISE}
    rows = []
    for cb in NOISE:
        t, L, frac, expo, drift = rn[cb]
        print(f"noise c_mean {cb}: exponent {expo:.3f}, final fraction {frac[-1]:.4f} (lever {cb}), drift {drift:.1e}")
        rows += [[cb, f"{a:g}", f"{b:.4f}", f"{f:.5f}"] for a, b, f in zip(t, L, frac)]
    write_csv("coupled_noise_coarsening.csv", ["mean_composition", "time", "domain_size", "precipitate_fraction"], rows)
    noise_snapshots()
    noise_kinetics(rn)
    noise_movie()
