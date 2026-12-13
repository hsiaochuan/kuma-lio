"""
Colored LiDAR map of SLAM results: run_sfm refines the image poses and the intrinsics against the merged map, then
run_colorize colors the map with them.

    python colorize.py <bag>_faster_lio_result [...] [--steps run_sfm run_colorize]

Reads in each result folder
    images/                      <name>.jpg, where <name> is the first column of the trajectory
    ba/traj_ba.txt               the poses that the map was merged with; else pgo/traj_pgo.txt, else traj_log.txt
    map_post.ply                 run_mls's map (slam_test.py --if_mls), else map.ply, run_merge's (--if_merge)
    colmap/database.db           COLMAP features and verified matches, else balvm/database.db
    mask.jpg                     optional, nothing is colored from its black parts (the vehicle)
and writes
    sfm/traj_sfm.txt, sfm/camera.yaml, sfm/sparse/     run_sfm
    map_color.ply                                      run_colorize
In config/camera, <dataset>.yaml is the camera calibration, sfm.yaml and colorize.yaml are the options of the programs.
"""

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

import yaml

ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT / "build"
CONFIG_DIR = ROOT / "config" / "camera"
STEPS = ["run_sfm", "run_colorize"]

# camera calibration: the first pattern found in the name of the result folder
CALIBS = {
    "AMtown|AMvalley": "mars_lvig_am.yaml",
    "HKisland|HKairport": "mars_lvig_hk.yaml",
}


def find_calib(result_dir: Path) -> Path:
    for pattern, fname in CALIBS.items():
        if re.search(pattern, result_dir.name):
            return CONFIG_DIR / fname
    raise FileNotFoundError(f"no camera calibration for {result_dir.name}, give --calib")


def first_existing(result_dir: Path, names: List[str]) -> Path:
    for name in names:
        if (result_dir / name).exists():
            return result_dir / name
    raise FileNotFoundError(f"no {' / '.join(names)} in {result_dir}")


def load_options(config: Path) -> List[str]:
    with open(config, encoding="utf-8") as f:
        return [word for key, value in (yaml.safe_load(f) or {}).items() for word in (f"--{key}", str(value))]


def run(command: List[str]):
    print("+", " ".join(command), flush=True)
    start = time.time()
    subprocess.run(command, check=True)
    print(f"  {Path(command[0]).name}: {time.time() - start:.0f} s", flush=True)


def colorize(result_dir: Path, calib: Optional[Path], sfm_config: Path, colorize_config: Path, steps: List[str]):
    images_dir = first_existing(result_dir, ["images"])
    # the same choice as run_merge's in slam_test.py: the map and the images must have the same poses
    poses = first_existing(result_dir, ["ba/traj_ba.txt", "pgo/traj_pgo.txt", "traj_log.txt"])
    map_fname = first_existing(result_dir, ["map_post.ply", "map.ply"])
    if map_fname.stat().st_mtime < poses.stat().st_mtime:
        print(f"  warning: {map_fname} is older than {poses}, run run_merge and run_mls again if it was "
              "merged with other poses")
    sfm_dir = result_dir / "sfm"

    if "run_sfm" in steps:
        database = first_existing(result_dir, ["colmap/database.db", "balvm/database.db"])
        run([str(BUILD_DIR / "run_sfm"),
             "--pose_fname", str(poses),
             "--map_fname", str(map_fname),
             "--images_dir", str(images_dir),
             "--database_fname", str(database),
             "--calib_fname", str(calib or find_calib(result_dir)),
             "--out", str(sfm_dir)] + load_options(sfm_config))

    if "run_colorize" in steps:
        mask = result_dir / "mask.jpg"
        run([str(BUILD_DIR / "run_colorize"),
             "--pose_fname", str(first_existing(result_dir, ["sfm/traj_sfm.txt"])),
             "--map_fname", str(map_fname),
             "--images_dir", str(images_dir),
             "--calib_fname", str(first_existing(result_dir, ["sfm/camera.yaml"])),
             "--out", str(result_dir / "map_color.ply")]
            + (["--mask_fname", str(mask)] if mask.exists() else []) + load_options(colorize_config))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("result_dirs", nargs="+", type=Path, help="<bag>_faster_lio_result folders")
    parser.add_argument("--calib", type=Path, help="camera calibration; default: by the folder name, in config/camera")
    parser.add_argument("--sfm_config", type=Path, default=CONFIG_DIR / "sfm.yaml")
    parser.add_argument("--colorize_config", type=Path, default=CONFIG_DIR / "colorize.yaml")
    parser.add_argument("--steps", nargs="+", choices=STEPS, default=STEPS)
    args = parser.parse_args()

    subprocess.run(["make", "-C", str(BUILD_DIR), "-j4"] + STEPS, check=True, stdout=subprocess.DEVNULL)
    failed = []
    for result_dir in args.result_dirs:
        result_dir = result_dir.resolve()
        print(f"== {result_dir}", flush=True)
        try:
            colorize(result_dir, args.calib, args.sfm_config, args.colorize_config, args.steps)
        except (FileNotFoundError, subprocess.CalledProcessError) as e:
            print(f"  failed: {e}", flush=True)
            failed.append(result_dir.name)
    if failed:
        sys.exit("failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()
