import subprocess

num_runs = 3
args = []
for run_num in range(num_runs):
    for scene in ["boxes", "cabin", "christmas", "coffee", "nerdy_robot", "small_city"]:
    args_slam_raw_l1_mlp = [
        "--config", f"configs/rgbd/rawslam/{scene}/{scene}_raw_l1_mlp.yaml",
        "--eval", "|&", "tee", f"prints/{scene}_raw_l1_mlp_{run_num}"]
    args_slam_raw_l2_mlp = [
        "--config", f"configs/rgbd/rawslam/{scene}/{scene}_raw_l2_mlp.yaml",
        "--eval", "|&", "tee", f"prints/{scene}_raw_l2_mlp_{run_num}"]
    args.append(args_slam_raw_l1_mlp)
    args.append(args_slam_raw_l2_mlp)



script = "slam.py"
for arg in args:
    print(f"Running {script}...")
    subprocess.run(["python", script] + arg, check=True)
    print(f"Finished {script}.")
    print("")
