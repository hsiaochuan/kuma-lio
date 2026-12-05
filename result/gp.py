"""Run GP odometry on the supported local rosbag datasets."""

import argparse
from pathlib import Path
import subprocess
import tempfile
import time

from slam_test import SLAMTestRunner
from evo import EvoException

REPO = Path(__file__).resolve().parents[1]
DATA = Path("/media/hsiaochuan/hsiaochuan-data")
GP_BIN = REPO / "build/run_gp"
# T_Body_Prism translation from NTU VIRAL calibration/leica_prism.yaml.
NTU_PRISM_LEVER = (-0.293656, -0.012288, -0.273095)
# GrandTour <seq>_prism.txt (Leica MS60 prism position): the prism in the STIM320 (estimate body) frame,
# R * p_box + t with stim320_imu of tf.yaml (read as T_child_box). p_box = (0.308838, -0.038313, -0.234944) is
# box_base_to_prism of leggedrobotics/grand_tour_box (box_model/urdf/box/boxi_description.yaml); it agrees within
# 3 mm with a fit of INS vs prism on 6 missions.
GROUNDTOUR_PRISM_LEVER = (0.023815, -0.027361, 0.393475)
LEVER_ARMS = {"ntu_viral": NTU_PRISM_LEVER, "groundtour_hesai": GROUNDTOUR_PRISM_LEVER}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+",
                        choices=("mcd_viral", "mcd_viral_ouster", "hilti_2023", "ntu_viral",
                                 "groundtour_hesai"),
                        default=["mcd_viral"])
    parser.add_argument("--sequences", nargs="+", help="Bag names without .bag")
    parser.add_argument("--mode", choices=("lo", "lio"), default="lio")
    parser.add_argument("--data-root", type=Path, default=DATA)
    parser.add_argument("--output-root", type=Path, default=REPO / "result/test_results/gp")
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--duration", type=float, default=-1.0, help="-1 replays the full bag")
    parser.add_argument("--if_rviz", action="store_true")
    args = parser.parse_args()

    mcd = args.data_root / "MCD_VIRAL"
    hilti = args.data_root / "hilti2023"
    ntu = args.data_root / "ntu_viral"
    mcd_viral_ouster = args.data_root / "MCD_VIRAL/raw/ouster"
    # GrandTour bags from result/GroundTour/to_bag.py: Hesai XT32 + STIM320 and Livox Mid-360 + its IMU in each bag.
    groundtour = args.data_root / "GroundTour/bags"
    groundtour_gt = groundtour / "ground-truth"
    suffix = "_lo" if args.mode == "lo" else ""
    datasets = {
        "mcd_viral": (mcd / "bag", mcd / "ground_truth", {
            "ntu_*.bag": f"mcd_viral_atv{suffix}.yaml",
            "kth_*.bag": f"mcd_viral_handheld{suffix}.yaml",
            "tuhh_*.bag": f"mcd_viral_handheld{suffix}.yaml",
        }),
        "hilti_2023": (hilti, hilti / "groundtruth", {
            "site*_handheld_*.bag": "hilti_2023_handheld_lo.yaml",
        }),
        "ntu_viral": (ntu, ntu / "groundtruth", {"*.bag": f"ntu_viral{suffix}.yaml"}),
        "mcd_viral_ouster": (mcd_viral_ouster, mcd_viral_ouster / "groundtruth", {
            "tuhh_*.bag": f"mcd_viral_ouster_handheld{suffix}.yaml"
        }),
        "groundtour_hesai": (groundtour, groundtour_gt, {"*.bag": f"groundtour_hesai{suffix}.yaml"}),
    }

    selected = set(args.sequences or [])
    runs = []
    for dataset in dict.fromkeys(args.datasets):
        bags, truth, configs = datasets[dataset]
        for pattern, config in configs.items():
            for bag in sorted(bags.resolve().glob(pattern)):
                if not selected or bag.stem in selected:
                    # GrandTour: GRI-1_2024-11-04-10-57-34.bag -> GRI-1_prism.txt
                    gt_name = bag.stem.split("_")[0] + "_prism" if dataset.startswith("groundtour") else bag.stem
                    runs.append((dataset, bag, truth / f"{gt_name}.txt", config))
    missing = selected - {bag.stem for _, bag, _, _ in runs}
    if missing:
        parser.error("Unknown sequences: " + ", ".join(sorted(missing)))
    if not runs:
        parser.error("No bags found for the selected datasets")

    args.output_root.mkdir(parents=True, exist_ok=True)
    batch = Path(tempfile.mkdtemp(prefix="run-", dir=args.output_root.resolve()))
    print(f"Results: {batch}", flush=True)
    runner = SLAMTestRunner()
    core = rviz = None
    failed = False
    try:
        quiet = dict(stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            ready = subprocess.run(["rosnode", "list"], timeout=2, **quiet).returncode == 0
        except subprocess.TimeoutExpired:
            ready = False
        if not ready:
            core = subprocess.Popen(["roscore"], **quiet)
            time.sleep(3)
        if args.if_rviz:
            rviz = subprocess.Popen(["rviz", "-d", str(REPO / "rviz_cfg/loam_livox.rviz")], **quiet)

        for dataset, bag, gt, config in runs:
            out = batch / dataset / bag.stem
            out.mkdir(parents=True)
            log = out / "run.log"
            traj = out / "traj_log.txt"
            print(f"{dataset}/{bag.stem}  {config}", flush=True)
            try:
                with log.open("w") as stream:
                    subprocess.run(
                        [str(GP_BIN), "--config_file", str(REPO / "config/gp" / config),
                         "--bag_file", str(bag), "--output_dir", str(out),
                         "--start", str(args.start), "--duration", str(args.duration),
                         "--scan_wait_ms", "50" if args.if_rviz else "0"],
                        cwd=REPO, stdout=stream, stderr=subprocess.STDOUT, check=True,
                    )
                if not traj.is_file() or traj.stat().st_size == 0:
                    raise ValueError("No trajectory produced")
                if gt.is_file():
                    ate = runner.evaluate_ate(str(gt), str(traj), lever_arm=LEVER_ARMS.get(dataset))
                    print(f"  ATE {ate:.3f} m", flush=True)
                else:
                    print("  Ground truth unavailable", flush=True)
            except (subprocess.CalledProcessError, EvoException, OSError, ValueError) as exc:
                print(f"  {exc}. Log: {log}", flush=True)
                failed = True
    finally:
        for process in (rviz, core):
            if process is not None and process.poll() is None:
                process.terminate()
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
