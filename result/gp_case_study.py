"""Planar LiDAR case study of the GP recursive estimator (GRECO, Sec. "Case Study"), figures in the style of SERE.

    python3 gp_case_study.py                  # build and run app/gp_case_study.cc (about 1 min), plot the figures
    python3 gp_case_study.py --plot_only      # plot the existing CSV files again
    python3 gp_case_study.py --runs 50        # quick run

The CSV files go to result/case_sere/, the paper figures to ../paper/images:
    case_traj     truth and estimate on the four Lissajous curves (10 ms knot interval)
    case_interp   error and 2-sigma band of the interpolated pose, every millisecond (curve D, 10 ms)
    case_mc       Monte Carlo: averaged error on curve A; RMSE and ANEES over time on every curve

    python3 gp_case_study.py --compare        # recursive estimator vs batch smoother (about 2 min), cmp_summary.csv
"""
import argparse
import os
import subprocess

import matplotlib
import sys

matplotlib.use("Agg")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../paper"))
import plot_font  # noqa: E402  LM Roman 8
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "case_sere")
PAPER_IMAGES = os.path.join(HERE, "..", "paper", "images")
BIN = os.path.join(HERE, "..", "build", "gp_case_study")
PAPER_W, PAPER_W2 = 3.45, 7.16  # IEEE column and page width [in]
C_EST, C_GT, C_BAND = "#1565C0", "#D62728", "0.55"
HX, HY = 20.0, 15.0  # room half sizes [m]
QUAL_DT = 0.01       # knot interval of the qualitative runs [s]
CURVE_COL = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "D": "#f2a600"}  # default categorical slots 1-4


def paper_style():
    plt.rcParams.update({**plot_font.RC, "font.size": 8, "axes.linewidth": 0.6,
                         "grid.linewidth": 0.4, "grid.alpha": 0.35, "legend.frameon": False,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6})


def load(name):
    d = np.genfromtxt(os.path.join(OUT, name), delimiter=",", names=True)
    return {k: d[k] for k in d.dtype.names}


def fig_traj(path):
    """Truth (red) and estimate (blue) on the four curves, inside the room."""
    paper_style()
    fig, axs = plt.subplots(1, 4, figsize=(PAPER_W2, 1.55))
    for i, (ax, c) in enumerate(zip(axs, "ABCD")):
        q = load(f"qual_{c}.csv")
        ax.plot([-HX, HX, HX, -HX, -HX], [-HY, -HY, HY, HY, -HY], color="0.3", lw=0.8)
        ax.plot(q["gt_x"], q["gt_y"], color=C_GT, lw=2.2, label="Ground truth")
        ax.plot(q["x"], q["y"], color=C_EST, lw=0.8, label="Estimate")
        ax.set_aspect("equal")
        ax.set_xlim(-HX - 1, HX + 1), ax.set_ylim(-HY - 1, HY + 1)
        ax.set_xticks([-20, -10, 0, 10, 20]), ax.set_yticks([-15, 0, 15])
        ax.set_xlabel(r"$x$ (m)", labelpad=1)
        if i == 0:
            ax.set_ylabel(r"$y$ (m)", labelpad=1)
        else:
            ax.set_yticklabels([])
        ax.set_title(f"({c})", fontsize=8, pad=2)
    axs[0].legend(loc="upper center", bbox_to_anchor=(2.2, 1.32), ncol=2, fontsize=7)
    fig.tight_layout(pad=0.2, w_pad=0.5)
    fig.savefig(path)
    plt.close(fig)


def fig_interp(path, curve="D"):
    """Error of the interpolated pose with its 2-sigma band over the whole run, evaluated every millisecond."""
    paper_style()
    q = load(f"qual_{curve}.csv")
    rows = [("x", "gt_x", "sx", r"$x$ (mm)"), ("y", "gt_y", "sy", r"$y$ (mm)"), ("psi", "gt_psi", "spsi", r"$\psi$ (mrad)")]
    fig, axs = plt.subplots(3, 1, figsize=(PAPER_W, 2.6), sharex=True)
    for ax, (e, g, s, lab) in zip(axs, rows):
        err, sig = (q[e] - q[g]) * 1e3, q[s] * 1e3
        ax.fill_between(q["t"], -2 * sig, 2 * sig, color=C_BAND, alpha=0.35, lw=0, label=r"$\pm2\sigma$")
        ax.plot(q["t"], err, color=C_EST, lw=0.5, label="Error")
        ax.set_ylabel(lab, labelpad=1)
        ax.grid(True)
    axs[0].legend(loc="upper right", ncol=2, fontsize=7)
    axs[-1].set_xlabel("Time (s)", labelpad=1)
    axs[-1].set_xlim(0, q["t"][-1])
    fig.tight_layout(pad=0.2, h_pad=0.3)
    fig.align_ylabels(axs)
    fig.savefig(path)
    plt.close(fig)


def bins(t, v, width=0.1, rms=False):
    """Average v over bins of `width` seconds (root mean square if rms)."""
    k = np.floor(t / width - 1e-9).astype(int)
    n = np.bincount(k)
    m = np.bincount(k, v * v if rms else v) / n
    return (np.arange(len(n)) + 0.5) * width, np.sqrt(m) if rms else m


def fig_mc(path):
    """Top: averaged error over the runs on curve A with the RMSE band. Bottom: RMSE and ANEES on every curve. Every
    line is averaged over 100 ms bins, one LiDAR revolution."""
    paper_style()
    b = load("mc_bias.csv")
    d = np.genfromtxt(os.path.join(OUT, "mc_curve.csv"), delimiter=",", names=True, dtype=None, encoding=None)
    fig, axs = plt.subplots(2, 3, figsize=(PAPER_W2, 3.0), sharex=True)
    for ax, (e, lab) in zip(axs[0], [("x", r"$x$ (mm)"), ("y", r"$y$ (mm)"), ("psi", r"$\psi$ (mrad)")]):
        tc, mu = bins(b["t"], b[f"mean_{e}"] * 1e3)
        _, rm = bins(b["t"], b[f"rmse_{e}"] * 1e3, rms=True)
        ax.fill_between(tc, -rm, rm, color=C_BAND, alpha=0.35, lw=0, label="$\\pm$RMSE")
        ax.plot(tc, mu, color="k", lw=0.9, label="Averaged error")
        ax.axhline(0, color="k", lw=0.4)
        ax.set_ylabel(lab, labelpad=1)
        ax.grid(True)
    axs[0, 0].legend(loc="lower right", ncol=2, fontsize=7)
    for c in "ABCD":
        k = d["curve"] == c
        tc, rp = bins(d["t"][k], d["rmse_pos"][k] * 1e3, rms=True)
        _, ry = bins(d["t"][k], d["rmse_psi"][k] * 1e3, rms=True)
        _, an = bins(d["t"][k], d["anees"][k])
        axs[1, 0].plot(tc, rp, color=CURVE_COL[c], lw=0.9, label=f"({c})")
        axs[1, 1].plot(tc, ry, color=CURVE_COL[c], lw=0.9)
        axs[1, 2].plot(tc, an, color=CURVE_COL[c], lw=0.9)
    axs[1, 2].axhline(1.0, color="k", lw=0.6, ls=":")
    axs[1, 0].set_ylabel("Position RMSE (mm)", labelpad=1)
    axs[1, 1].set_ylabel("Yaw RMSE (mrad)", labelpad=1)
    axs[1, 2].set_ylabel("ANEES", labelpad=1)
    axs[1, 0].legend(loc="upper center", ncol=4, fontsize=7, handlelength=1.2, columnspacing=0.8)
    for ax in axs[1]:
        ax.set_xlabel("Time (s)", labelpad=1)
        ax.grid(True)
        ax.set_ylim(bottom=0)
    axs[1, 0].set_ylim(top=axs[1, 0].get_ylim()[1] * 1.2)
    axs[1, 0].set_xlim(0, 20)
    fig.tight_layout(pad=0.2, h_pad=0.4, w_pad=0.6)
    fig.savefig(path)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--plot_only", action="store_true", help="skip the run, plot the existing CSV files")
    p.add_argument("--runs", type=int, default=100, help="Monte Carlo runs")
    p.add_argument("--compare", action="store_true", help="recursive estimator vs batch smoother, table only")
    a = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.compare:
        if not a.plot_only:
            subprocess.run([BIN, f"--out_dir={OUT}", f"--runs={a.runs}", "--compare"], check=True)
        print(open(os.path.join(OUT, "cmp_summary.csv")).read())
        return
    if not a.plot_only:
        subprocess.run([BIN, f"--out_dir={OUT}", f"--runs={a.runs}"], check=True)
    os.makedirs(PAPER_IMAGES, exist_ok=True)
    fig_traj(os.path.join(PAPER_IMAGES, "case_traj.pdf"))
    fig_interp(os.path.join(PAPER_IMAGES, "case_interp.pdf"))
    fig_mc(os.path.join(PAPER_IMAGES, "case_mc.pdf"))
    print(open(os.path.join(OUT, "mc_summary.csv")).read())


if __name__ == "__main__":
    main()
