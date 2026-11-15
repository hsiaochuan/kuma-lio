import os
import subprocess

RESPLE_BIN = "../build/run_resple"
DATA = "/mnt/data/home/hsiaochuan/data/MCD_VIRAL/bag"
bags = [
    "ntu_day_02",
]
config = "../config/resple/mcd_viral_atv.yaml"
for bag in bags:
    out = f"{DATA}/{bag}_resple_result"
    os.makedirs(out, exist_ok=True)
    rviz = subprocess.Popen(
        ["rviz", "-d", "../rviz_cfg/loam_livox.rviz"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    subprocess.run([RESPLE_BIN,
                    "--config_file", config,
                    "--bag_file", f"{DATA}/{bag}.bag",
                    "--output_dir", out,
                    ])
