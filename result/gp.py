"""Run run_gp (the recursive GP LIO) on MCD-VIRAL bags and print the ATE, optionally next to run_resple.

    python3 gp.py                          # the bags below, GP only
    python3 gp.py --bags ntu_day_02 tuhh_night_09 --resple
    python3 gp.py --config ../config/gp/my_test.yaml --bags kth_day_06

The ATE is slam_test.py's evaluate_ate (evo associate + SE3 alignment on traj_log.txt).
"""
import argparse
import os
import subprocess
import time

from slam_test import SLAMTestRunner

APPS = {
    "gp": ("../build/run_gp", "../config/gp"),
    "resple": ("../build/run_resple", "../config/resple"),
}
DATA = "/media/hsiaochuan/hsiaochuan-data/MCD_VIRAL/bag"
GT = "/media/hsiaochuan/hsiaochuan-data/MCD_VIRAL/ground_truth"
bags = [
    "ntu_day_02",
    "tuhh_night_09",
]


def ensure_roscore():
    """The nodes need a master: start roscore when none answers."""
    if subprocess.run(["rosnode", "list"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
        return None
    core = subprocess.Popen(["roscore"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(3)
    return core


def default_config(app: str, bag: str) -> str:
    platform = "mcd_viral_atv" if bag.startswith("ntu") else "mcd_viral_handheld"
    return os.path.join(APPS[app][1], platform + ".yaml")


def run(app: str, bag: str, config: str, suffix: str, wait_ms: int) -> float:
    out = f"{DATA}/{bag}_{app}{suffix}_result"
    os.makedirs(out, exist_ok=True)
    cmd = [APPS[app][0], "--config_file", config, "--bag_file", f"{DATA}/{bag}.bag", "--output_dir", out]
    if app == "gp":
        cmd += ["--scan_wait_ms", str(wait_ms)]
    with open(os.path.join(out, "log.txt"), "w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    traj = os.path.join(out, "traj_log.txt")
    gt = os.path.join(GT, bag + ".txt")
    if not (os.path.exists(traj) and os.path.exists(gt)):
        return float("nan")
    return SLAMTestRunner.evaluate_ate(None, gt, traj)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bags", nargs="+", default=bags)
    parser.add_argument("--config", default="", help="GP config for every bag (default: config/gp/<platform>.yaml)")
    parser.add_argument("--suffix", default="", help="appended to the result dir name, to keep variants apart")
    parser.add_argument("--resple", action="store_true", help="also run run_resple on the same bags")
    parser.add_argument("--wait_ms", type=int, default=0, help="run_gp --scan_wait_ms (50 for rviz)")
    args = parser.parse_args()

    core = ensure_roscore()
    rows = []
    for bag in args.bags:
        ate_gp = run("gp", bag, args.config or default_config("gp", bag), args.suffix, args.wait_ms)
        ate_rs = run("resple", bag, default_config("resple", bag), "", 0) if args.resple else float("nan")
        rows.append((bag, ate_gp, ate_rs))
        print(f"{bag:16s} GP {ate_gp:.3f}" + (f"  RESPLE {ate_rs:.3f}" if args.resple else ""), flush=True)
    print("\nbag              GP      RESPLE")
    for bag, a, b in rows:
        print(f"{bag:16s} {a:.3f}   {b:.3f}")
    if core is not None:
        core.terminate()


if __name__ == "__main__":
    main()
