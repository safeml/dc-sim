import os
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--numepisodes', type=int, default=10, help='Number of episodes to run')
args = parser.parse_args()

# models = {"ppo_throughput_10_0.3s_seed0_perFlowThr_16042026.cleanrl_model":2}
# models = {"ppo_cleanrl_1M+170k_norm.cleanrl_model":2}
models = {"ppo_throughput_hp_2_0.3s_22042026.cleanrl_model":2}

# norm_path = f"trained_models/ppo_cleanrl_norm.pkl"
norm_path = f"trained_models/ppo_throughput_hp_2_0.3s_norm_22042026.pkl"


# models = {"ppo_cleanrl_latest.cleanrl_model":2}

for model,rewardtype in models.items():
  #put the correct path, check if directories exist
  os.makedirs(os.path.expanduser("~/conga-drl/kan/logs_scen2_0.3s_hp"), exist_ok=True)
  path = f"trained_models/{model}"
  log_path = os.path.expanduser(f"~/conga-drl/kan/logs_scen2_0.3s_hp/ppo_{model}.log")
  netstats_log_path = os.path.expanduser(f"~/conga-drl/kan/logs_scen2_0.3s_hp/netstats_ppo_{model}.log")
  episodic_log_path = os.path.expanduser(f"~/conga-drl/kan/logs_scen2_0.3s_hp/episodic_ppo_{model}.log")
  reward_log_path = os.path.expanduser(f"~/conga-drl/kan/logs_scen2_0.3s_hp/reward_ppo_{model}.log")
  mean_fct_log_path = os.path.expanduser(f"~/conga-drl/kan/logs_scen2_0.3s_hp/fct_ppo_{model}.log")
  mean_throughput_log_path = os.path.expanduser(f"~/conga-drl/kan/logs_scen2_0.3s_hp/throughput_ppo_{model}.log")

  command = f"python3 generate_ppo_traces.py --rewardtype={rewardtype} --name={model} --modelpath={path} --normpath={norm_path} --numepisodes={args.numepisodes}"
  bash_command = f"{command} > {log_path} 2>&1"
  print(bash_command)
  os.system(bash_command)
  os.system(f"grep NETSTAT {log_path} > {netstats_log_path}")
  os.system(f"grep episodic {log_path} > {episodic_log_path}")
  os.system(f"grep duration {log_path} > {mean_fct_log_path}")
  os.system(f"grep '^mean throughput' {log_path} > {mean_throughput_log_path}")
  os.system(f"cat {episodic_log_path} |tr '=' ','|grep eval_episode > {reward_log_path}")
 
