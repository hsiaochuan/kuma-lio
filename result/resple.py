import os
import signal
import subprocess
import time

RESPLE_BIN = "../build/run_resple"
RESPLE_ONLINE_BIN = "../build/run_resple_online"
DATA = "/media/hsiaochuan/hsiaochuan-data/MCD_VIRAL/bag"
bags = [
    "ntu_day_02",
]
config = "../config/resple/mcd_viral_atv.yaml"
OFFLINE = False
# online only: extra arguments of rosbag play, e.g. ["--start", "10", "--duration", "60"] or ["-r", "0.5"]
PLAY_ARGS = []


def ensure_roscore():
    """The nodes and rviz need a master: start roscore when none answers."""
    if subprocess.run(["rosnode", "list"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
        return None
    core = subprocess.Popen(["roscore"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(3)
    return core


core = ensure_roscore()
for bag in bags:
    out = f"{DATA}/{bag}_resple_result"
    os.makedirs(out, exist_ok=True)
    rviz = subprocess.Popen(
        ["rviz", "-d", "../rviz_cfg/loam_livox.rviz"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    if OFFLINE:
        subprocess.run([RESPLE_BIN,
                        "--config_file", config,
                        "--bag_file", f"{DATA}/{bag}.bag",
                        "--output_dir", out,
                        ])
    else:
        # the node subscribes first, then rosbag play feeds it at the recorded rate
        node = subprocess.Popen([RESPLE_ONLINE_BIN,
                                 "--config_file", config,
                                 "--output_dir", out,
                                 ])
        time.sleep(3)
        subprocess.run(["rosbag", "play", f"{DATA}/{bag}.bag", *PLAY_ARGS])
        time.sleep(3)  # the scans still in the node's queue
        node.send_signal(signal.SIGINT)  # ends ros::spin(), the node saves traj_log.txt and exits
        node.wait()
if core is not None:
    core.terminate()
