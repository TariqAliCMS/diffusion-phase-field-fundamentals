"""Shared helpers: run the solvers, read their output, consistent plot style."""
import csv
import glob
import os
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "bin")
RUNS = os.path.join(ROOT, "runs")
RESULTS = os.path.join(ROOT, "results")
FIGS = os.path.join(ROOT, "docs", "figures")

PHASE = matplotlib.colors.LinearSegmentedColormap.from_list(
    "phase", [(0.0, "#e0a800"), (0.5, "#000000"), (1.0, "#c0141e")])

COLORS = {"explicit": "#c0392b", "implicit": "#2471a3", "cn": "#239b56",
          "spectral": "#7d3c98", "exact": "#1c2833"}
LABELS = {"explicit": "explicit", "implicit": "implicit",
          "cn": "Crank–Nicolson", "spectral": "spectral"}

plt.rcParams.update({"font.size": 19, "axes.titlesize": 19, "axes.labelsize": 19,
                     "xtick.labelsize": 17, "ytick.labelsize": 17,
                     "legend.fontsize": 16, "lines.linewidth": 3.4, "lines.markersize": 7,
                     "axes.linewidth": 1.6, "xtick.major.width": 1.5, "ytick.major.width": 1.5,
                     "xtick.major.size": 6, "ytick.major.size": 6, "lines.markeredgewidth": 1.8,
                     "axes.grid": False, "savefig.dpi": 300, "legend.frameon": False})


def diffusion(method, problem, nx, dx, dt, tend, D, out=None):
    """Run bin/diffusion1d; return (max_error, x, c_num, c_exact) (arrays None without out)."""
    args = [os.path.join(BIN, "diffusion1d"), method, problem, str(nx), repr(dx),
            repr(dt), repr(tend), repr(D)] + ([out] if out else [])
    line = subprocess.run(args, check=True, capture_output=True, text=True).stdout.split()
    err = float(line[-1])
    if out:
        x, cn, ce = np.loadtxt(out, unpack=True)
        return err, x, cn, ce
    return err, None, None, None


def phasefield(model, init, nx, ny, dx, dt, nsteps, nout, name, param=None):
    """Run bin/phasefield into runs/<name>; return the run directory."""
    d = os.path.join(RUNS, name)
    os.makedirs(d, exist_ok=True)
    for f in glob.glob(os.path.join(d, "c_*.bin")):
        os.remove(f)
    args = [os.path.join(BIN, "phasefield"), model, init, str(nx), str(ny), repr(dx),
            repr(dt), str(nsteps), str(nout), d] + ([repr(param)] if param is not None else [])
    subprocess.run(args, check=True)
    return d


def snapshots(d, shape):
    """[(step, field)] for every c_<step>.bin in run directory d."""
    out = []
    for f in sorted(glob.glob(os.path.join(d, "c_*.bin"))):
        out.append((int(f[-12:-4]), np.fromfile(f).reshape(shape)))
    return out


def write_csv(name, header, rows):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print("wrote", os.path.relpath(path, ROOT))


def savefig(fig, name):
    os.makedirs(FIGS, exist_ok=True)
    path = os.path.join(FIGS, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.relpath(path, ROOT))
