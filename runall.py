import subprocess
import time

dataset = "rawslam"
num_runs = 1
args=[]
scene="bottles"
#args.append(["--config", f"configs/rgbd/rawslam/{scene}/{scene}_raw_l1reinhard_logexp_maxgradweight_ssimTrue_short.yaml", "--eval"])
        
if dataset == "rawslam":    
    for run_num in range(num_runs):
        for scene in ["cabin"]: #bottles", "boxes", "cabin", "candles", "christmas", "coat_rack", "coffee", "kitchen", "nerdy_robot", "small_city"]:
            #LDR
            #args.append(["--config", f"configs/rgbd/rawslam/{scene}/{scene}_l1reinhard_logexp_maxgradweight_ssimFalse.yaml", "--eval"])
            #args.append(["--config", f"configs/rgbd/rawslam/{scene}/{scene}_l1reinhard_logexp_ssimFalse.yaml", "--eval"])
            #args.append(["--config", f"configs/rgbd/rawslam/{scene}/{scene}_l1reinhard_logexp.yaml", "--eval"])
            #args.append(["--config", f"configs/rgbd/rawslam/{scene}/{scene}_l1reinhard_logexp_maxgradweight.yaml", "--eval"])
            #args.append(["--config", f"configs/rgbd/rawslam/{scene}/{scene}_l1reinhard.yaml", "--eval"])
            
            #HDR
            #args.append(["--config", f"configs/rgbd/rawslam/{scene}/{scene}_raw_l1reinhard_logexp.yaml", "--eval"])
            #args.append(["--config", f"configs/rgbd/rawslam/{scene}/{scene}_raw_l1reinhard_logexp_maxgradweight.yaml", "--eval"])
            #args.append(["--config", f"configs/rgbd/rawslam/{scene}/{scene}_raw_l1reinhardperc_logexp.yaml", "--eval"])
            #args.append(["--config", f"configs/rgbd/rawslam/{scene}/{scene}_raw_l1reinhardperc_logexp_maxgradweight.yaml", "--eval"])
            #args.append(["--config", f"configs/rgbd/rawslam/{scene}/{scene}_raw_l1reinhardperc_logexp_ssimTrue.yaml", "--eval"])
            #args.append(["--config", f"configs/rgbd/rawslam/{scene}/{scene}_raw_l1reinhard_logexp_ssimTrue.yaml", "--eval"])
            #args.append(["--config", f"configs/rgbd/rawslam/{scene}/{scene}_raw_l1reinhardperc_logexp_maxgradweight_ssimTrue.yaml", "--eval"])
            #args.append(["--config", f"configs/rgbd/rawslam/{scene}/{scene}_raw_l1reinhard.yaml", "--eval"])

            #SHORT
            args.append(["--config", f"configs/rgbd/rawslam/{scene}/{scene}_raw_l1reinhard_logexp_maxgradweight_ssimTrue_short.yaml", "--eval"])
            args.append(["--config", f"configs/rgbd/rawslam/{scene}/{scene}_l1reinhard_logexp_maxgradweight_short.yaml", "--eval"])
            args.append(["--config", f"configs/rgbd/rawslam/{scene}/{scene}_srgb_l1_short.yaml", "--eval"]) 
        
#if dataset == "tum":    
#    for run_num in range(3):
#        for scene in ["fr2_xyz"]: #, "fr3_office", "fr1_desk"]:
#            #Baseline
#            #args.append(["--config", f"configs/rgbd/tum/{scene}.yaml", "--eval"])
#            
#            #LDR
#            #args.append(["--config", f"configs/rgbd/tum/{scene}_l1reinhard_logexp.yaml", "--eval"])
#            args.append(["--config", f"configs/rgbd/tum/{scene}_l1reinhard_logexp_maxgradweight.yaml", "--eval"])
        
script = "slam.py"
for arg in args:
    print(f"Running {script}...")
    subprocess.run(["python", script] + arg, check=True)
    print(f"Finished {script}.")
    print("")
    time.sleep(30)
