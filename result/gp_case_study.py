"""One-click planar LiDAR case study: the GP two-node filter vs CTE-MLO's single-state filter.

    python3 gp_case_study.py                  # build gp_case_study.cc, run it (about 3 min), plot every figure
    python3 gp_case_study.py --plot_only      # plot the existing CSV files again
    python3 gp_case_study.py --runs 30 --sweep_runs 5     # quick run

Needs g++ (C++17), Eigen 3 and gflags (Ubuntu: apt install g++ libeigen3-dev libgflags-dev), numpy, scipy,
matplotlib. The program is built into build/ and every CSV and PNG goes to result/, both next to this script.

Scene: rigid body on a 20 s quasi-periodic path (three sines per axis) in a known 40 m x 30 m room, rotating 2-D LiDAR (10 Hz, 1800 points per revolution, range noise
2 cm), yaw spinning at about 2 rad/s with a 6 Hz vibration (peak angular acceleration 30 rad/s^2),
windows 20, 30, 50 ms.

Figures:
    fig1_trajectory    room, truth and both estimates (20 ms window)
    fig2_error_band    x and yaw error with the 2-sigma band of each filter (20 ms window)
    fig3_rmse_time     Monte Carlo RMSE over time of position and yaw, every window length
    fig4_summary       overall RMSE and ANEES vs window length, window-midpoint evaluation
    fig5_sweep         overall RMSE and ANEES vs the prior scale s (q_pos, q_yaw multiplied by s)
Paper figures (PDF, in ../paper/images; labels of GRECO.tex):
    case_scene         true path of the qualitative run (fig:scene)
    case_curve         yaw error over one interval under constant yaw acceleration, eq. (yaw) (fig:curve)
    case_mc            per-run RMSE and NEES over time, median and 10-90 % band over the runs, 300 ms bins (fig:mc)
"""
import argparse
import os
import subprocess

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2

COL = {"gp": "tab:blue", "cte": "tab:orange"}
LABEL = {"gp": "GP two-node (ours)", "cte": "CTE-MLO single state"}
HX, HY = 20.0, 15.0  # room half sizes, as in the C++ program


def load(path):
    """CSV with a header row -> dict of column arrays (strings kept for non-numeric columns)."""
    with open(path) as f:
        head = f.readline().strip().split(",")
        rows = [line.strip().split(",") for line in f if line.strip()]
    out = {}
    for i, h in enumerate(head):
        col = [r[i] for r in rows]
        try:
            out[h] = np.array(col, dtype=float)
        except ValueError:
            out[h] = np.array(col)
    return out


def sel(d, **kw):
    m = np.ones(len(next(iter(d.values()))), dtype=bool)
    for k, v in kw.items():
        m &= np.isclose(d[k], v) if isinstance(v, float) else (d[k] == v)
    return {k: a[m] for k, a in d.items()}


def anees_band(n_samples, dof=3, conf=0.95):
    n = dof * n_samples
    return chi2.ppf((1 - conf) / 2, n) / n, chi2.ppf(1 - (1 - conf) / 2, n) / n


def fig_trajectory(out, q):
    fig, ax = plt.subplots(figsize=(7, 5.4))
    ax.plot([-HX, HX, HX, -HX, -HX], [-HY, -HY, HY, HY, -HY], "k-", lw=2, label="walls")
    ax.plot(q["gt_x"], q["gt_y"], "k--", lw=1, label="truth")
    for m in ("gp", "cte"):
        ax.plot(q[m + "_x"], q[m + "_y"], color=COL[m], lw=1, label=LABEL[m])
    step = max(len(q["t"]) // 40, 1)
    for i in range(0, len(q["t"]), step):
        ax.arrow(q["gt_x"][i], q["gt_y"][i], 1.5 * np.cos(q["gt_psi"][i]), 1.5 * np.sin(q["gt_psi"][i]),
                 head_width=0.4, color="gray", lw=0.5)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("trajectory (arrows: heading)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig1_trajectory.png"), dpi=150)
    plt.close(fig)


def fig_error_band(out, q, delta):
    fig, axs = plt.subplots(2, 2, figsize=(13, 6), sharex=True)
    for col, m in enumerate(("gp", "cte")):
        for row, (k, s, gt, unit, sc) in enumerate((("x", "sx", "gt_x", "mm", 1e3), ("psi", "spsi", "gt_psi", "mrad", 1e3))):
            ax = axs[row, col]
            e = (q[m + "_" + k] - q[gt]) * sc
            b = 2 * q[m + "_" + s] * sc
            ax.fill_between(q["t"], -b, b, color=COL[m], alpha=0.25, label=r"$\pm 2\sigma$")
            ax.plot(q["t"], e, color=COL[m], lw=0.8, label="error")
            ax.set_ylabel(f"{'x' if k == 'x' else 'yaw'} error [{unit}]")
            ax.grid(alpha=0.3)
            if row == 0:
                ax.set_title(f"{LABEL[m]}, window {delta * 1e3:.0f} ms")
                ax.legend(fontsize=8, loc="upper right")
    for ax in axs[1]:
        ax.set_xlabel("t [s]")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig2_error_band.png"), dpi=150)
    plt.close(fig)


def fig_rmse_time(out, mc):
    deltas = sorted(set(mc["delta"]))
    fig, axs = plt.subplots(2, len(deltas), figsize=(4 * len(deltas), 6), sharey="row")
    for c, d in enumerate(deltas):
        for m in ("gp", "cte"):
            s = sel(mc, delta=float(d), method=m)
            axs[0, c].semilogy(s["t"], s["rmse_pos"] * 1e3, color=COL[m], lw=0.8, label=LABEL[m])
            axs[1, c].semilogy(s["t"], s["rmse_yaw"] * 1e3, color=COL[m], lw=0.8)
        axs[0, c].set_title(f"window {d * 1e3:.0f} ms")
        axs[1, c].set_xlabel("t [s]")
        for r in range(2):
            axs[r, c].grid(alpha=0.3, which="both")
    axs[0, 0].set_ylabel("position RMSE [mm]")
    axs[1, 0].set_ylabel("yaw RMSE [mrad]")
    axs[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig3_rmse_time.png"), dpi=150)
    plt.close(fig)


def fig_summary(out, sm):
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for ev, ls, mk, mfc in (("mid", "-", "o", None),):
        for m in ("gp", "cte"):
            s = sel(sm, eval=ev, method=m)
            kw = dict(color=COL[m], ls=ls, marker=mk, mfc=mfc, label=f"{LABEL[m]}, {ev}")
            axs[0].loglog(s["delta"] * 1e3, s["rmse_pos"] * 1e3, **kw)
            axs[1].loglog(s["delta"] * 1e3, s["rmse_yaw"] * 1e3, **kw)
            axs[2].loglog(s["delta"] * 1e3, s["anees"], **kw)
    axs[2].axhline(1.0, color="k", lw=0.8)
    ticks = sorted(set(np.round(sm["delta"] * 1e3).astype(int)))
    for ax, y in zip(axs, ("position RMSE [mm]", "yaw RMSE [mrad]", "ANEES (3 dof)")):
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("window length [ms]")
        ax.set_ylabel(y)
        ax.grid(alpha=0.3, which="both")
    axs[0].legend(fontsize=7, handlelength=3.5)
    fig.suptitle("pose at the window midpoint after its update (same data for both)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig4_summary.png"), dpi=150)
    plt.close(fig)


def fig_sweep(out, sw):
    deltas = sorted(set(sw["delta"]))
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for d, ls in zip(deltas, ("-", "--", ":", "-.")):
        for m in ("gp", "cte"):
            s = sel(sw, delta=float(d), method=m)
            kw = dict(color=COL[m], ls=ls, marker=".", label=f"{LABEL[m]}, {d * 1e3:.0f} ms")
            axs[0].loglog(s["scale"], s["rmse_pos"] * 1e3, **kw)
            axs[1].loglog(s["scale"], s["rmse_yaw"] * 1e3, **kw)
            axs[2].loglog(s["scale"], s["anees"], **kw)
    axs[2].axhline(1.0, color="k", lw=0.8)
    for ax, y in zip(axs, ("position RMSE [mm]", "yaw RMSE [mrad]", "ANEES (3 dof)")):
        ax.set_xlabel("prior scale s (q_pos, q_yaw times s)")
        ax.set_ylabel(y)
        ax.grid(alpha=0.3, which="both")
    axs[0].legend(fontsize=7, handlelength=3.5)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig5_sweep.png"), dpi=150)
    plt.close(fig)


def print_tables(sm, sw):
    print("\nwindow  eval  | pos RMSE gp / cte [mm] | yaw RMSE gp / cte [mrad] | ANEES gp / cte")
    for d in sorted(set(sm["delta"])):
        for ev in ("mid",):
            g, c = sel(sm, delta=float(d), eval=ev, method="gp"), sel(sm, delta=float(d), eval=ev, method="cte")
            print(f"{d * 1e3:4.0f} ms {ev:4s}  | {g['rmse_pos'][0] * 1e3:8.2f} / {c['rmse_pos'][0] * 1e3:8.2f}   "
                  f"| {g['rmse_yaw'][0] * 1e3:8.3f} / {c['rmse_yaw'][0] * 1e3:8.3f}     "
                  f"| {g['anees'][0]:6.2f} / {c['anees'][0]:6.2f}")
    print("\nbest prior scale of each filter (mid evaluation, minimum of the position RMSE)")
    for d in sorted(set(sw["delta"])):
        for m in ("gp", "cte"):
            s = sel(sw, delta=float(d), method=m)
            i = int(np.argmin(s["rmse_pos"]))
            print(f"{d * 1e3:4.0f} ms {m:4s}: s = {s['scale'][i]:8.3g}, pos {s['rmse_pos'][i] * 1e3:6.2f} mm, "
                  f"yaw {s['rmse_yaw'][i] * 1e3:6.3f} mrad, ANEES {s['anees'][i]:6.2f}")


HERE = os.path.dirname(os.path.abspath(__file__))
QUAL_DELTA = 0.02  # window of fig1 and fig2, kQualDeltaMs in the C++ program
PAPER_IMAGES = os.path.join(HERE, "..", "paper", "images")
PAPER_COL = {"gp": "#1565C0", "cte": "#D62728"}  # blue: GRECO, red: single state


PAPER_W, PAPER_W2 = 3.45, 7.16  # IEEE column and page width [in]
PAPER_NAME = {"gp": "Interpolation", "cte": "Propagation"}
PAPER_LS = {"gp": "-", "cte": "--"}


def paper_style():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "TeX Gyre Termes", "Nimbus Roman",
                                                                "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 8, "pdf.fonttype": 42, "axes.linewidth": 0.6,
                         "grid.linewidth": 0.4, "grid.alpha": 0.35, "legend.frameon": False,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6})


def fig_paper_scene(path, q, sc):
    """Paper figure: true path of the qualitative run. Also prints the largest yaw change within one revolution and the
    yaw-rate and yaw-acceleration ranges quoted in the text."""
    paper_style()
    fig, ax = plt.subplots(figsize=(PAPER_W, 2.4))
    ax.plot(q["gt_x"], q["gt_y"], color=PAPER_COL["gp"], lw=1.4)
    ax.set_aspect("equal")
    ax.set_xlabel("$x$ (m)", labelpad=1)
    ax.set_ylabel("$y$ (m)", labelpad=1)
    ax.grid(True)
    fig.tight_layout(pad=0.2)
    fig.savefig(path)
    plt.close(fig)
    rev = 1.0 / 10.0  # one revolution [s]
    psi_u = np.unwrap(sc["gt_psi"])
    change = [np.ptp(psi_u[(sc["t"] > t0) & (sc["t"] <= t0 + rev)]) for t0 in np.arange(0.0, sc["t"][-1] - rev, rev)]
    step = np.hypot(np.diff(q["gt_x"]), np.diff(q["gt_y"]))
    print(f"scene: path length {step.sum():.1f} m, largest yaw change in one revolution {max(change):.3f} rad, "
          f"omega {q['gt_om'].min():.2f}..{q['gt_om'].max():.2f} rad/s, peak |alpha| {np.abs(q['gt_alpha']).max():.1f} rad/s^2")


def fig_paper_curve(path, a_psi):
    """Paper figure: yaw error over one interval under a constant yaw acceleration a_psi, eq. (yaw) of the paper.
    One-sided prediction from the true initial state, best intercept and slope (least squares), two-endpoint cubic."""
    paper_style()
    fig, axs = plt.subplots(1, 2, figsize=(PAPER_W, 1.6))
    for ax, d in zip(axs, (0.02, 0.05)):
        s = np.linspace(0.0, d, 201)
        quad = 0.5 * a_psi * s ** 2
        line = 0.5 * a_psi * (d * s - d * d / 6.0)  # least-squares line of s^2 on [0, d]
        ax.plot(s * 1e3, -quad * 1e3, color=PAPER_COL["cte"], ls=":", lw=1.5, label="Propagation")
        ax.plot(s * 1e3, (line - quad) * 1e3, color=PAPER_COL["cte"], ls="--", lw=1.4, label="Best line")
        ax.plot(s * 1e3, 0 * s, color=PAPER_COL["gp"], lw=1.5, label="Interpolation")
        ax.set_xlim(0, d * 1e3)
        ax.set_title(rf"$\Delta t={d * 1e3:.0f}$ ms", fontsize=8, pad=2)
        ax.set_xlabel("$s$ (ms)", labelpad=1)
        ax.grid(True)
    axs[0].set_ylabel("Yaw error (mrad)", labelpad=1)
    axs[0].legend(loc="lower left", fontsize=6.5, handlelength=1.8)
    fig.tight_layout(pad=0.2, w_pad=0.6)
    fig.savefig(path)
    plt.close(fig)


def load_runs(path):
    """mc_runs.csv -> dict of arrays; method as 0 (gp) / 1 (cte)."""
    d = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding=None)
    return {k: d[k] for k in d.dtype.names}


def run_bins(r, width=0.3):
    """Per-run statistics pooled over bins of `width` seconds (300 ms holds whole 20, 30 and 50 ms intervals).
    Returns bin centres and arrays [run, bin] of position RMSE, yaw RMSE and NEES per degree of freedom."""
    runs = np.unique(r["run"])
    b = np.floor(r["t"] / width + 1e-9).astype(int)
    nb = b.max() + 1
    out = []
    for key in ("se_pos", "se_yaw", "nees"):
        a = np.zeros((len(runs), nb))
        n = np.zeros((len(runs), nb))
        np.add.at(a, (np.searchsorted(runs, r["run"]), b), r[key])
        np.add.at(n, (np.searchsorted(runs, r["run"]), b), 1)
        out.append(a / n)
    tc = (np.arange(nb) + 0.5) * width
    return tc, np.sqrt(out[0]), np.sqrt(out[1]), out[2] / 3.0


def fig_paper_mc(path, mr, lo=10, hi=90):
    """Paper figure: distribution over the Monte Carlo runs of the per-run position RMSE, yaw RMSE and NEES at the
    interior query times, pooled over 300 ms bins: median and the lo-hi percentile band, every interval length."""
    paper_style()
    deltas = sorted(set(mr["delta"]))
    fig, axs = plt.subplots(3, len(deltas), figsize=(PAPER_W2, 3.5), sharex=True)
    for c, d in enumerate(deltas):
        top = np.zeros(3)
        for m in ("gp", "cte"):
            k = np.isclose(mr["delta"], d) & (mr["method"] == m)
            tc, rp, ry, ne = run_bins({key: v[k] for key, v in mr.items()})
            for row, (v, sc) in enumerate(((rp, 1e3), (ry, 1e3), (ne, 1.0))):
                q = np.percentile(v * sc, [lo, 50, hi], axis=0)
                axs[row, c].fill_between(tc, q[0], q[2], color=PAPER_COL[m], alpha=0.22, lw=0)
                axs[row, c].plot(tc, q[1], color=PAPER_COL[m], lw=1.4, label=PAPER_NAME[m] if row == 0 else None)
                top[row] = max(top[row], q[2].max())
        axs[2, c].axhline(1.0, color="k", lw=0.9, ls=":")
        axs[0, c].set_title(rf"$\Delta t={d * 1e3:.0f}$ ms", fontsize=8, pad=2)
        axs[2, c].set_xlabel("Time (s)", labelpad=1)
        axs[2, c].set_xlim(0, tc[-1] + 0.15)
        for r in range(3):
            axs[r, c].set_ylim(0, 1.08 * max(top[r], 1.0 if r == 2 else 0.0))
            axs[r, c].grid(True, which="major")
    axs[0, 0].set_ylabel("Position RMSE (mm)", labelpad=1)
    axs[1, 0].set_ylabel("Yaw RMSE (mrad)", labelpad=1)
    axs[2, 0].set_ylabel(r"NEES$/3$", labelpad=1)
    axs[0, 0].legend(loc="lower right", ncol=2, fontsize=7, handlelength=2.0)
    fig.tight_layout(pad=0.2, h_pad=0.3, w_pad=0.4)
    fig.subplots_adjust(left=0.075)
    fig.align_ylabels(axs[:, 0])
    fig.savefig(path)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default=os.path.join(HERE, "result"))
    p.add_argument("--plot_only", action="store_true", help="skip build and run, plot the existing CSV files")
    p.add_argument("--runs", type=int, default=100, help="Monte Carlo runs per window length")
    p.add_argument("--sweep_runs", type=int, default=20, help="runs per point of the prior-scale sweep")
    p.add_argument("--paper_dir", default=PAPER_IMAGES, help="where the paper figures go")
    a = p.parse_args()

    out = a.out_dir
    os.makedirs(out, exist_ok=True)
    if not a.plot_only:
        subprocess.run(["/home/hsiaochuan/slam/faster-lio/build/gp_case_study", f"--out_dir={out}", f"--runs={a.runs}", f"--sweep_runs={a.sweep_runs}"], check=True)

    q = load(os.path.join(out, "qual.csv"))
    sm = load(os.path.join(out, "summary.csv"))
    sw = load(os.path.join(out, "sweep.csv"))
    fig_trajectory(out, q)
    fig_error_band(out, q, QUAL_DELTA)
    fig_rmse_time(out, load(os.path.join(out, "mc.csv")))
    fig_summary(out, sm)
    fig_sweep(out, sw)
    os.makedirs(a.paper_dir, exist_ok=True)
    pd = a.paper_dir
    fig_paper_scene(os.path.join(pd, "case_scene.pdf"), q, load(os.path.join(out, "scan.csv")))
    fig_paper_curve(os.path.join(pd, "case_curve.pdf"), np.abs(q["gt_alpha"]).max())
    fig_paper_mc(os.path.join(pd, "case_mc.pdf"), load_runs(os.path.join(out, "mc_runs.csv")))
    print_tables(sm, sw)
    print(f"\nfigures written to {out}, paper figures to {a.paper_dir}")


if __name__ == "__main__":
    main()