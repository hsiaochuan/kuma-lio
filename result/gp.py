import os
import subprocess
import time

from slam_test import SLAMTestRunner

GP_BIN = "../build/run_gp"
DATA = "/media/hsiaochuan/hsiaochuan-data/MCD_VIRAL/bag"
GT = "/media/hsiaochuan/hsiaochuan-data/MCD_VIRAL/ground_truth"
bags = [
    "ntu_day_02",
]
config = "../config/gp/mcd_viral_atv.yaml"  # handheld bags (kth, tuhh): mcd_viral_handheld.yaml


def ensure_roscore():
    """The node and rviz need a master: start roscore when none answers."""
    if subprocess.run(["rosnode", "list"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
        return None
    core = subprocess.Popen(["roscore"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(3)
    return core


core = ensure_roscore()
rviz = subprocess.Popen(["rviz", "-d", "../rviz_cfg/loam_livox.rviz"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
for bag in bags:
    out = f"{DATA}/{bag}_gp_result"
    os.makedirs(out, exist_ok=True)
    # run_gp sleeps --scan_wait_ms (default 50) after each scan so rviz keeps up
    subprocess.run([GP_BIN, "--config_file", config, "--bag_file", f"{DATA}/{bag}.bag", "--output_dir", out])
    traj, gt = os.path.join(out, "traj_log.txt"), os.path.join(GT, bag + ".txt")
    if os.path.exists(traj) and os.path.exists(gt):
        print(f"{bag} ATE {SLAMTestRunner.evaluate_ate(None, gt, traj):.3f}", flush=True)
if core is not None:
    core.terminate()
