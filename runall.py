import subprocess

args_slam_srgb = [
    "--config", "configs/rgbd/rawslam/small_city/small_city.yaml",
    "--eval"]
args_slam_raw_l1_mlp = [
    "--config", "configs/rgbd/rawslam/small_city/small_city_raw_l1_mlp.yaml",
    "--eval"]
args_slam_raw_l1 = [
    "--config", "configs/rgbd/rawslam/small_city/small_city_raw_l1.yaml",
    "--eval"]

args = ["--scene", "small_city"]
script = "extract.py"
print(f"Running {script}...")
subprocess.run(["python", script] + args, check=True)
print(f"Finished {script}.")
print("")

args = [args_slam_raw_l1, args_slam_raw_l1, args_slam_raw_l1]

script = "slam.py"
for arg in args:
    print(f"Running {script}...")
    subprocess.run(["python", script] + arg, check=True)
    print(f"Finished {script}.")
    print("")
