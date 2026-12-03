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

COLORS = {"explicit": "#c0392b", "implicit": "#2471a3", "cn": "#239b56",
          "spectral": "#7d3c98", "exact": "#1c2833"}
LABELS = {"explicit": "explicit (FTCS)", "implicit": "implicit (BTCS)",
          "cn": "Crank–Nicolson", "spectral": "Fourier spectral"}

plt.rcParams.update({"font.size": 16.5, "axes.titlesize": 17, "axes.labelsize": 16.5,
                     "legend.fontsize": 14, "lines.linewidth": 2.6, "lines.markersize": 7.5,
                     "axes.linewidth": 1.3, "xtick.major.width": 1.2, "ytick.major.width": 1.2,
                     "axes.grid": True,
                     "grid.alpha": 0.25, "savefig.dpi": 300, "legend.frameon": False})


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
