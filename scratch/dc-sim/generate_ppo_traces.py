import argparse
import time
from ns3gym import ns3env
import numpy as np
from time import gmtime, strftime
import gym
#from matplotlib import pyplot as plt
import os
import torch.nn as nn
#import matplotlib.pyplot as plt

from torch.distributions.normal import Normal
import numpy
import torch
import json
#import pandas as pd
import pickle

class Ns3GymWrapper(gym.Env):
    """
    Wraps an ns-3 Gym env to be fully Gym 0.26+ compatible.
    Ensures step() returns (obs, reward, terminated, truncated, info_dict)
    and reset() returns (obs, info)
    """
    def __init__(self, env):
        super().__init__()
        self.env = env
        # copy spaces
        self.observation_space = env.observation_space
        self.action_space = env.action_space

    def step(self, action):
        result = self.env.step(action)

        # ns-3 env old API: obs, reward, done, info
        if len(result) == 4:
            obs, reward, done, info = result
            terminated = done
            truncated = False
        elif len(result) == 5:
            obs, reward, terminated, truncated, info = result
        else:
            raise ValueError(f"Unexpected step() return length: {len(result)}")

        # convert info to dict if not already
        if not isinstance(info, dict):
            info = {"message": str(info)}

        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)

        # handle both APIs
        if isinstance(result, tuple):
            obs, info = result
        else:
            obs = result
            info = {}
        return obs, {}  # Gym expects (obs, info) tuple

    def render(self, mode="human"):
        return self.env.render(mode=mode)

    def close(self):
        return self.env.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Name of evaluation')
    parser.add_argument('--name',
                    default='evaluate',
                    help='Name of the evaluation which will be used to save logs')
    parser.add_argument('--modelpath',
                    default=None,
                    help='Path towards the trained model')
    parser.add_argument('--normpath',
                    default=None,
                    help='Path towards the norm pickle file')
    parser.add_argument('--numepisodes',
                    type=int,
                    default=1,
                    help='Number of episodes to run')
    parser.add_argument('--rewardtype',
                    type=int,
                    default=0,
                    help='Reward type')
  
    args = parser.parse_args()
    nameEvaluate =args.name
    model_path = args.modelpath
    norm_path = args.normpath
    numEpisodes = int(args.numepisodes)
    rewardtype = int(args.rewardtype)

#function to modify config.json with the new values
def update_config_file(config_updates):
    config_file_path = 'config.json'
    with open(config_file_path, 'r') as config_file:
        config = json.load(config_file)

    for key, value in config_updates.items():
        keys = key.split('.')  
        d = config
        for k in keys[:-1]: 
            d = d[k]
        d[keys[-1]] = value 
    with open(config_file_path, 'w') as config_file:
        json.dump(config, config_file, indent=4)

def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer

class Agent(nn.Module):
    def __init__(self, envs):
        super().__init__()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(np.array(envs.single_observation_space.shape).prod(), 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(np.array(envs.single_observation_space.shape).prod(), 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, np.prod(envs.single_action_space.shape)), std=0.01),
        )
        self.actor_logstd = nn.Parameter(torch.zeros(1, np.prod(envs.single_action_space.shape)))

        # self.actor_mean = layer_init(nn.Linear(init_layer_size, action_layer_size), std=0.01)
        # self.critic = layer_init(nn.Linear(init_layer_size, 1), std=1.0)

        #self.critic = nn.Sequential(
        #    layer_init(nn.Linear(np.array(envs.single_observation_space.shape).prod(), 64)),
        #    nn.Tanh(),
        #    layer_init(nn.Linear(64, 64)),
        #    nn.Tanh(),
        #    layer_init(nn.Linear(64, 1), std=1.0),
        #)

        #self.actor_logstd = nn.Parameter(torch.zeros(1, action_layer_size))
    def get_value(self, x):
        return self.critic.forward(x)

    def get_action_and_value(self, x, action=None):
        action_mean = self.actor_mean.forward(x)
        action_logstd = self.actor_logstd.expand_as(action_mean)
        action_std = torch.exp(action_logstd)
        probs = Normal(action_mean, action_std)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action).sum(1), probs.entropy().sum(1), self.critic.forward(x)

def make_env(env_id, idx, capture_video, run_name, gamma):
    def thunk():
        #os.sched_setaffinity(0, {idx % os.cpu_count()})  # Assign core based on seed
 
        if capture_video and idx == 0:
            # env = gym.make(env_id, render_mode="rgb_array")
            env = ns3env.Ns3Env(stepTime=0.3)
            wrapped_env = Ns3GymWrapper(env)
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        else:
            # env = gym.make(env_id)
            env = ns3env.Ns3Env(stepTime=0.3)
            wrapped_env = Ns3GymWrapper(env)
        #env = gym.wrappers.FlattenObservation(env)  # deal with dm_control's Dict observation space
        # env = gym.wrappers.RecordEpisodeStatistics(env)
        wrapped_env = gym.wrappers.RecordEpisodeStatistics(wrapped_env)
        #env = gym.wrappers.ClipAction(env)
        wrapped_env = gym.wrappers.ClipAction(wrapped_env)
        #env = gym.wrappers.NormalizeObservation(env)
        wrapped_env = gym.wrappers.NormalizeObservation(wrapped_env)
        #env = gym.wrappers.TransformObservation(env, lambda obs: np.clip(obs, -10, 10))
        #env = gym.wrappers.NormalizeReward(env, gamma=gamma)
        wrapped_env = gym.wrappers.NormalizeReward(wrapped_env, gamma=gamma)
        #env = gym.wrappers.TransformReward(env, lambda reward: np.clip(reward, -10, 10))

        # attach helper methods here (TOP LEVEL)
        def get_normalization():
            e = wrapped_env
            obs_rms = None
            ret_rms = None

            while hasattr(e, "env"):
                if hasattr(e, "obs_rms"):
                    obs_rms = e.obs_rms
                if hasattr(e, "return_rms"):
                    ret_rms = e.return_rms
                e = e.env

            return obs_rms, ret_rms

        def save_normalization():
            obs_rms, ret_rms = get_normalization()
            return {
                "obs_mean": obs_rms.mean,
                "obs_var": obs_rms.var,
                "obs_count": obs_rms.count,
                "ret_mean": ret_rms.mean,
                "ret_var": ret_rms.var,
                "ret_count": ret_rms.count,
            }

        def load_normalization(data):
            obs_rms, ret_rms = get_normalization()
            obs_rms.mean = data["obs_mean"]
            obs_rms.var = data["obs_var"]
            obs_rms.count = data["obs_count"]
            ret_rms.mean = data["ret_mean"]
            ret_rms.var = data["ret_var"]
            ret_rms.count = data["ret_count"]

        wrapped_env.get_normalization = get_normalization
        wrapped_env.save_normalization = save_normalization
        wrapped_env.load_normalization = load_normalization

        return wrapped_env


    return thunk

envs = gym.vector.AsyncVectorEnv([make_env("ns3-v0", 0, False, "test", 0.99)])

if os.path.exists(norm_path):
    with open(norm_path, "rb") as f:
        data = pickle.load(f)

    envs.call("load_normalization", data)

    print("Loaded normalization stats.")
else:
    print("WARNING: No normalization stats found!")

agent = Agent(envs).to("cpu")

agent.load_state_dict(torch.load(model_path, map_location=torch.device("cpu")))

inputs = []
outputs = []
episodic_returns = []
episodes_idx = 0


while episodes_idx < numEpisodes:
  # Update config.json
#   config_updates = {}
#   config_updates['simulation.seed'] = episodes_idx+1
#   config_updates['simulation.reward'] = rewardtype

#   update_config_file(config_updates)
  num_steps = 200 #134 #80 #134 #400 #134 #computed from step time and episide lenght (END_TIME in dc-sim.cc)
  obs, _ = envs.reset()  
  print(obs)
  total_reward = 0.0
  step_idx = 0

  while step_idx < num_steps:
    with torch.no_grad():
        inputs_tensor = torch.tensor(obs, dtype=torch.float32)
        #print(inputs_tensor)
        actions = agent.actor_mean(inputs_tensor.to("cpu"))
        # actions.zero_()
        print("Starting STEP :", step_idx)
        next_obs, rewards, _, _, infos = envs.step(actions.cpu().numpy())
        if "final_info" in infos:
            for info in infos["final_info"]:
                if "episode" not in info:
                    continue
                print(f"eval_episode={len(episodic_returns)}, episodic_return={info['episode']['r']}")
                episodic_returns += [info["episode"]["r"]]
        inputs.append(obs)
        outputs.append(actions.cpu().numpy())
        # outputs.append(actions)
        obs = next_obs
        total_reward += rewards
        step_idx += 1 
  #total_reward = total_reward/num_episodes
  print("*****Average episodic reward:", total_reward)
  episodes_idx += 1

# Reset seed to 0
# update_config_file({'simulation.seed': 0})

#convert to tensor
print(inputs)
inputs_tensor = torch.tensor(inputs, dtype=torch.float32).squeeze()
print(inputs_tensor)
outputs_tensor = torch.tensor(outputs, dtype=torch.float32).unsqueeze(1)
# outputs_tensor = torch.stack(outputs)
# outputs_tensor = outputs_tensor.unsqueeze(1)
print(outputs_tensor)
with torch.no_grad():
   actions = agent.actor_mean.forward(inputs_tensor)
print(actions)
inputs_tensor = torch.tensor(inputs, dtype=torch.float32).squeeze()
#from kan import create_dataset_from_data
# from pykan.kan import KAN, create_dataset_from_data
#dataset= create_dataset_from_data(inputs_tensor, outputs_tensor)
#dataset_name = os.path.expanduser(f"~/conga-drl/kan/logs/{args.name}_{args.numepisodes}.pt")
#data_csv_name = os.path.expanduser(f"~/conga-drl/kan/logs/{args.name}_{args.numepisodes}.csv")

#torch.save(dataset, dataset_name)

#train_input = dataset['train_input'].numpy()
#test_input = dataset['test_input'].numpy()
#train_label = dataset['train_label'].numpy()
#test_label = dataset['test_label'].numpy()
# all_input = numpy.concatenate((train_input, test_input), axis=0)
# all_label = numpy.concatenate((train_label, test_label), axis=0)
# all_data = numpy.concatenate((all_input, all_label), axis=1)


# df = pd.DataFrame(all_data)
# df.to_csv(data_csv_name, index=False)
