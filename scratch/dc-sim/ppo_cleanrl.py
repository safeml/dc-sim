#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import time
from ns3gym import ns3env
import numpy as np
from time import gmtime, strftime
#from stable_baselines3 import TD3
#from stable_baselines3.common.noise import NormalActionNoise, OrnsteinUhlenbeckActionNoise
import os
import random
from dataclasses import dataclass
from typing import Callable
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
from torch.distributions.normal import Normal
from torch.utils.tensorboard import SummaryWriter
#from pykan.kan import KAN
import sys
import gym
import json
import pickle

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def get_normalization_stats(envs):
    env = envs.envs[0]  # take first env (all share stats)

    obs_rms = None
    return_rms = None

    while hasattr(env, "env"):
        if hasattr(env, "obs_rms"):
            obs_rms = env.obs_rms
        if hasattr(env, "return_rms"):
            return_rms = env.return_rms
        env = env.env

    return obs_rms, return_rms

def evaluate(
    model_path: str,
    make_env: Callable,
    env_id: str,
    eval_episodes: int,
    run_name: str,
    Model: torch.nn.Module,
    k: int,
    g: int,
    device: torch.device = torch.device("cpu"),
    seed: int = 0,
    capture_video: bool = False,
    gamma: float = 0.99,
):
    envs = gym.vector.AsyncVectorEnv([make_env(env_id, 0, capture_video, run_name, gamma, seed)])
    agent = Model(envs).to(device)  # Pass k and g here
    agent.load_state_dict(torch.load(model_path, map_location=device))
    # agent.eval()

    obs, _ = envs.reset()
    episodic_returns = []
    while len(episodic_returns) < eval_episodes:
        actions, _, _, _ = agent.get_action_and_value(torch.Tensor(obs).to(device))
        next_obs, _, _, _, infos = envs.step(actions.cpu().numpy())
        if "final_info" in infos:
            for info in infos["final_info"]:
                if "episode" not in info:
                    continue
                print(f"eval_episode={len(episodic_returns)}, episodic_return={info['episode']['r']}")
                episodic_returns += [info["episode"]["r"]]
        obs = next_obs

    return episodic_returns


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 0
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = False
    """if toggled, cuda will be enabled by default"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "Kolmogorov-Arnold Networks for Online Reinforcement Learning"
    """the wandb's project name"""
    wandb_entity: str = None
    """the entity (team) of wandb's project"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""
    save_model: bool = True
    """whether to save model into the `runs/{run_name}` folder"""
    save_frequency: int = 20
    """how many iterations between each model save"""
    load_model: str = ""
    """the path to the model to load for continuing training"""
    upload_model: bool = False
    """whether to upload the saved model to huggingface"""
    hf_entity: str = ""
    """the user or org name of the model repository from the Hugging Face Hub"""

    # Algorithm specific arguments
    env_id: str = "ns3-v0"
    """the id of the environment"""
    total_timesteps: int = 1000000
    """total timesteps of the experiments"""
    learning_rate: float = 3e-4 #3e-3
    """the learning rate of the optimizer"""
    num_envs: int = 16 #16
    """the number of parallel game environments"""
    num_steps: int = 200 #200 #134 #80 #400 #134 #128 #2048 #20 #256 #computed from step time and episide lenght (END_TIME in dc-sim.cc)
    """the number of steps to run in each environment per policy rollout"""
    anneal_lr: bool = True
    """Toggle learning rate annealing for policy and value networks"""
    start_iteration: int = 1
    """the iteration to start training from (useful for resuming)"""
    gamma: float = 0.99
    """the discount factor gamma"""
    gae_lambda: float = 0.95
    """the lambda for the general advantage estimation"""
    num_minibatches: int = 2
    """the number of mini-batches"""
    update_epochs: int = 10 #16
    """the K epochs to update the policy"""
    norm_adv: bool = True
    """Toggles advantages normalization"""
    clip_coef: float = 0.2
    """the surrogate clipping coefficient"""
    clip_vloss: bool = True
    """Toggles whether or not to use a clipped loss for the value function, as per the paper."""
    ent_coef: float = 0.01 #0.0
    """coefficient of the entropy"""
    vf_coef: float = 0.5
    """coefficient of the value function"""
    max_grad_norm: float = 0.5
    """the maximum norm for the gradient clipping"""
    target_kl: float = None
    """the target KL divergence threshold"""

    # to be filled in runtime
    batch_size: int = 0
    """the batch size (computed in runtime)"""
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""

class Ns3GymWrapper(gym.Env): # depends on environment and versions. careful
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

    def _process_obs(self, obs):
        print(f"Obs shape: {len(obs)}")
        # already ndarray
        if isinstance(obs, np.ndarray):
            return obs.astype(np.float32)

        # dict → flatten
        if isinstance(obs, dict):
            # Sort keys to ensure the observation vector is always in the same order
            sorted_keys = sorted(obs.keys())
            return np.array([obs[k] for k in sorted_keys], dtype=np.float32)

        # list / tuple
        if isinstance(obs, (list, tuple)):
            return np.array(obs, dtype=np.float32)

        # fallback
        return np.array(obs, dtype=np.float32).flatten()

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

        # obs = self._process_obs(obs)

        # convert info to dict if not already
        # if not isinstance(info, dict):
        #     info = {"message": str(info)}

        # If info is the JSON string from ns-3 GetExtraInfo()
        if isinstance(info, str):
            try:
                # Parse the JSON string into a real dictionary
                info = json.loads(info)
            except json.JSONDecodeError:
                info = {"message": info}

        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        # obs = self.env.reset(**kwargs)
        print(f"DEBUG: Raw obs type: {type(result)} | Raw content: {result}")
        
        # handle both APIs
        if isinstance(result, tuple):
           obs, info = result
        else:
           obs = result
           info = {}

        print(f"DEBUG: Processed obs shape: {obs.shape}")

        return obs, {}  # Gym expects (obs, info) tuple

    def render(self, mode="human"):
        return self.env.render(mode=mode)

    def close(self):
        return self.env.close()

def make_env(env_id, idx, capture_video, run_name, gamma, seed):
    def thunk():
        os.sched_setaffinity(0, {idx % os.cpu_count()})  # Assign core based on seed
 
        if capture_video and idx == 0:
            # env = gym.make(env_id, render_mode="rgb_array")
            env = ns3env.Ns3Env(simSeed=seed + idx)
            wrapped_env = Ns3GymWrapper(env)
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        else:
            # env = gym.make(env_id)
            env = ns3env.Ns3Env(simSeed=seed + idx)
            wrapped_env = Ns3GymWrapper(env)
        #env = gym.wrappers.FlattenObservation(env)  # deal with dm_control's Dict observation space
        #env = gym.wrappers.RecordEpisodeStatistics(env)
        wrapped_env = gym.wrappers.RecordEpisodeStatistics(wrapped_env)
        #env = gym.wrappers.ClipAction(env)
        wrapped_env = gym.wrappers.ClipAction(wrapped_env)
        #env = gym.wrappers.NormalizeObservation(env)
        wrapped_env = gym.wrappers.NormalizeObservation(wrapped_env)
        #env = gym.wrappers.TransformObservation(env, lambda obs: np.clip(obs, -10, 10))
        #env = gym.wrappers.NormalizeReward(env, gamma=gamma)
        wrapped_env = gym.wrappers.NormalizeReward(wrapped_env, gamma=gamma)
        #env = gym.wrappers.TransformReward(env, lambda reward: np.clip(reward, -10, 10))
        # return env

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


if __name__ == "__main__":
    # parser = argparse.ArgumentParser(description='Start simulation script on/off')
    # parser.add_argument('--start',
    #                 type=int,
    #                 default=1,
    #                 help='Start ns-3 simulation script 0/1, Default: 1')
    # parser.add_argument('--iterations',
    #                 type=int,
    #                 default=1,
    #                 help='Number of iterations, Default: 1')
    # args = parser.parse_args()
    # startSim = bool(args.start)
    # iterationNum = int(args.iterations)

    port = 5555
    simTime = 100 # seconds
    stepTime = 5  # seconds
    seed = 0
    simArgs = {"--simTime": simTime,
           "--testArg": 123}
    debug = False

#env = ns3env.Ns3Env(port=port, stepTime=stepTime, startSim=startSim, simSeed=seed, simArgs=simArgs, debug=debug)
    #env = ns3env.Ns3Env()
    #reset_result = env.reset()
    #print("reset returns this", reset_result)
    #ac_space = env.action_space

    stepIdx = 0
    currIt = 0

    data = []
    #env_id = "ns3-v0"  # Replace with your environment 
    #num_envs = 8  # Number of parallel environments

# Create a vectorized environment
    

#model = TD3("MlpPolicy", env, verbose=1, action_noise=action_noise, tensorboard_log="./ddpg_tensorboard/")
#model.learn(total_timesteps=40000)
#model.save("td3_sdwan")
    #vec_env = model.get_env()

#del model # remove to demonstrate saving and loading

#model = TD3.load("trained_models/td3_sdwan")
#obs = vec_env.reset()

#currIt = 0
#while True:
#    print("******************* Iteration", currIt)
#    action, _states = model.predict(obs)
#    obs, rewards, dones, info = vec_env.step(action)
#    env.render("human")
#    currIt += 1
#    if currIt == iterationNum:
#      break



    args = tyro.cli(Args)
    args.batch_size = int(args.num_envs * args.num_steps)
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    args.num_iterations = args.total_timesteps // args.batch_size
    #create vector env
    #vector_env = gym.vector.make(args.env_id, num_envs=args.num_envs)

    k_values = [2]
    g_values = [3]

    for k in k_values:
        for g in g_values:
            # run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}__k{k}_g{g}_KAN"
            run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{time.strftime('%y-%m-%d-%H_%M_%S')}"
            if args.track:
                import wandb

                wandb.init(
                    project=args.wandb_project_name,
                    entity=args.wandb_entity,
                    sync_tensorboard=True,
                    config=vars(args),
                    name=run_name,
                    monitor_gym=True,
                    save_code=True,
                )
            writer = SummaryWriter(f"/home/hp/conga-drl/kan/runs/{run_name}") # TODO make sure this path exists
            writer.add_text(
                "hyperparameters",
                "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
            )

            # TRY NOT TO MODIFY: seeding
            random.seed(args.seed)
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            torch.backends.cudnn.deterministic = args.torch_deterministic

            device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

            #env setup
            #envs = gym.vector.SyncVectorEnv(
            envs = gym.vector.AsyncVectorEnv(
                [make_env(args.env_id, i, args.capture_video, run_name, args.gamma, args.seed) for i in range(args.num_envs)]
            )
            assert isinstance(envs.single_action_space, gym.spaces.Box), "only continuous action space is supported"
            #envs = vector_env
            agent = Agent(envs).to(device)
            optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

            # --- LOADING EXISTING MODEL ---
            if args.load_model != "":
                agent.load_state_dict(torch.load(args.load_model, map_location=device))
                print(f"Successfully loaded model from: {args.load_model}")
            # ------------------------------


            # ALGO Logic: Storage setup
            obs = torch.zeros((args.num_steps, args.num_envs) + envs.single_observation_space.shape).to(device)
            actions = torch.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape).to(device)
            logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)
            rewards = torch.zeros((args.num_steps, args.num_envs)).to(device)
            dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
            values = torch.zeros((args.num_steps, args.num_envs)).to(device)

            # Accumulators for episode-wide network statistics                                                                                                                                                  │
            episode_stats = [{"sum": {}, "count": 0} for _ in range(args.num_envs)] 

            # TRY NOT TO MODIFY: start the game
            global_step = 0
            start_time = time.time()
            #reset_result = env.reset()
            #print("reset returns this", reset_result)
   
            next_obs, _ = envs.reset() #envs.reset(seed=args.seed)
            next_obs = torch.Tensor(next_obs).to(device)
            next_done = torch.zeros(args.num_envs).to(device)

            for iteration in range(args.start_iteration, args.num_iterations + 1):
                # Annealing the rate if instructed to do so.
                if args.anneal_lr:
                    frac = 1.0 - (iteration - 1.0) / args.num_iterations
                    lrnow = frac * args.learning_rate
                    optimizer.param_groups[0]["lr"] = lrnow

                for step in range(0, args.num_steps):
                    global_step += args.num_envs
                    obs[step] = next_obs
                    dones[step] = next_done

                    # ALGO LOGIC: action logic
                    with torch.no_grad():
                        action, logprob, _, value = agent.get_action_and_value(next_obs)
                        values[step] = value.flatten()
                    actions[step] = action
                    logprobs[step] = logprob

                    # TRY NOT TO MODIFY: execute the game and log data.
                    next_obs, reward, terminations, truncations, infos = envs.step(action.cpu().numpy())
                    next_done = np.logical_or(terminations, truncations)
                    rewards[step] = torch.tensor(reward).to(device).view(-1)
                    next_obs, next_done = torch.Tensor(next_obs).to(device), torch.Tensor(next_done).to(device)

                    # Check for keys directly in infos (VectorEnv format)
                    for i in range(args.num_envs):
                        # Search for your specific keys (latency, loss, etc.) 
                        # which are now arrays in the 'infos' dict
                        for key in ["latency", "avg_throughput", "avg_log_throughput", "avg_perflow_throughput", "nb_flow", "loss"]:
                            if key in infos:
                                val = infos[key][i]
                                if key not in episode_stats[i]["sum"]:
                                    episode_stats[i]["sum"][key] = 0.0
                                episode_stats[i]["sum"][key] += val
                        
                        # Increment count if we actually found data
                        if "latency" in infos:
                            episode_stats[i]["count"] += 1


                    if "final_info" in infos:
                        reward_mean = []
                        for i, info in enumerate(infos["final_info"]):
                            if info and "episode" in info:
                                print(f"global_step={global_step}, episodic_return={info['episode']['r']}")
                                reward_mean.append(info["episode"]["r"])
                                writer.add_scalar("/home/hp/conga-drl/kan/charts/episodic_length", info["episode"]["l"], global_step)

                                # Log episode-wide averages
                                if episode_stats[i]["count"] > 0:
                                    for key, total in episode_stats[i]["sum"].items():
                                        avg = total / episode_stats[i]["count"]
                                        writer.add_scalar(f"network_avg/{key}", avg, global_step)

                                    # Reset for next episode
                                    episode_stats[i] = {"sum": {}, "count": 0}

                        writer.add_scalar("/home/hp/conga-drl/kan/charts/episodic_return", np.median(reward_mean), global_step) # TODO verify location

                # bootstrap value if not done
                with torch.no_grad():
                    next_value = agent.get_value(next_obs).reshape(1, -1)
                    advantages = torch.zeros_like(rewards).to(device)
                    lastgaelam = 0
                    for t in reversed(range(args.num_steps)):
                        if t == args.num_steps - 1:
                            nextnonterminal = 1.0 - next_done
                            nextvalues = next_value
                        else:
                            nextnonterminal = 1.0 - dones[t + 1]
                            nextvalues = values[t + 1]
                        delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                        advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
                    returns = advantages + values

                # flatten the batch
                b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
                b_logprobs = logprobs.reshape(-1)
                b_actions = actions.reshape((-1,) + envs.single_action_space.shape)
                b_advantages = advantages.reshape(-1)
                b_returns = returns.reshape(-1)
                b_values = values.reshape(-1)

                # Optimizing the policy and value network
                b_inds = np.arange(args.batch_size)
                clipfracs = []
                for epoch in range(args.update_epochs):
                    np.random.shuffle(b_inds)
                    for start in range(0, args.batch_size, args.minibatch_size):
                        end = start + args.minibatch_size
                        mb_inds = b_inds[start:end]

                        _, newlogprob, entropy, newvalue = agent.get_action_and_value(b_obs[mb_inds], b_actions[mb_inds])
                        logratio = newlogprob - b_logprobs[mb_inds]
                        ratio = logratio.exp()

                        with torch.no_grad():
                            # calculate approx_kl http://joschu.net/blog/kl-approx.html
                            old_approx_kl = (-logratio).mean()
                            approx_kl = ((ratio - 1) - logratio).mean()
                            clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]

                        mb_advantages = b_advantages[mb_inds]
                        if args.norm_adv:
                            mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                        # Policy loss
                        pg_loss1 = -mb_advantages * ratio
                        pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                        pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                        # Value loss
                        newvalue = newvalue.view(-1)
                        if args.clip_vloss:
                            v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                            v_clipped = b_values[mb_inds] + torch.clamp(
                                newvalue - b_values[mb_inds],
                                -args.clip_coef,
                                args.clip_coef,
                            )
                            v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                            v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                            v_loss = 0.5 * v_loss_max.mean()
                        else:
                            v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                        entropy_loss = entropy.mean()
                        loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef

                        optimizer.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                        optimizer.step()

                    if args.target_kl is not None and approx_kl > args.target_kl:
                        break

                y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
                var_y = np.var(y_true)
                explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

                # TRY NOT TO MODIFY: record rewards for plotting purposes
                # TODO update paths
                writer.add_scalar("/home/hp/conga-drl/kan/charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
                writer.add_scalar("/home/hp/conga-drl/kan/losses/value_loss", v_loss.item(), global_step)
                writer.add_scalar("/home/hp/conga-drl/kan/losses/policy_loss", pg_loss.item(), global_step)
                writer.add_scalar("/home/hp/conga-drl/kan/losses/entropy", entropy_loss.item(), global_step)
                writer.add_scalar("/home/hp/conga-drl/kan/losses/old_approx_kl", old_approx_kl.item(), global_step)
                writer.add_scalar("/home/hp/conga-drl/kan/losses/approx_kl", approx_kl.item(), global_step)
                writer.add_scalar("/home/hp/conga-drl/kan/losses/clipfrac", np.mean(clipfracs), global_step)
                writer.add_scalar("/home/hp/conga-drl/kan/losses/explained_variance", explained_var, global_step)
                print("SPS:", int(global_step / (time.time() - start_time)))
                writer.add_scalar("/home/hp/conga-drl/kan/charts/SPS", int(global_step / (time.time() - start_time)), global_step)

                writer.add_scalar("charts/action_std", agent.actor_logstd.exp().mean().item(), global_step)
                ## If std drops to zero too fast, the agent has stopped exploring and might be stuck in a local optimum. If it stays high, the agent is still "guessing."

                writer.add_histogram("observations/ce_values", b_obs, global_step)
                ## It shows the "congestion profile". As the agent learns, the congestion values (CE) should shift toward the lower end (left side of the histogram)

                writer.add_histogram("actions/distribution", b_actions, global_step)
                # If you see two peaks at -1 and 1, the agent is making "hard" decisions. if it's a bell curve around 0, it's splitting traffic evenly.

                writer.add_scalar("losses/value_mean", b_values.mean().item(), global_step)
                writer.add_scalar("losses/returns_mean", b_returns.mean().item(), global_step)
                ##  If value_mean is 10.0 but returns_mean is 2.0, your Critic is over-optimistic, which usually leads to a policy collapse shortly after.



                # --- PERIODIC SAVING ---
                if args.save_model and (iteration % args.save_frequency == 0 or iteration == args.num_iterations):
                    # Ensure directory exists
                    os.makedirs(f"/home/hp/conga-drl/kan/runs/{run_name}", exist_ok=True)

                    # Save a timestamped checkpoint
                    checkpoint_path = f"/home/hp/conga-drl/kan/runs/{run_name}/{args.exp_name}_iter_{iteration}.cleanrl_model"
                    torch.save(agent.state_dict(), checkpoint_path)

                    # Also save as 'latest' for easy recovery
                    latest_path = f"/home/hp/conga-drl/kan/runs/{run_name}/{args.exp_name}_latest.cleanrl_model"
                    torch.save(agent.state_dict(), latest_path)

                    norm_path = f"/home/hp/conga-drl/kan/runs/{run_name}/{args.exp_name}_norm.pkl"
                    # Save normalization stats
                    # obs_rms, return_rms = get_normalization_stats(envs)
                    
                    obs_rms, return_rms = envs.call("get_normalization")[0]
                    # data = envs.call("save_normalization")[0]
                    with open(norm_path, "wb") as f:
                        pickle.dump({
                            "obs_mean": obs_rms.mean,
                            "obs_var": obs_rms.var,
                            "obs_count": obs_rms.count,
                            "ret_mean": return_rms.mean,
                            "ret_var": return_rms.var,
                            "ret_count": return_rms.count,
                        }, f)

                    print(f"Iteration {iteration}: Model saved to {checkpoint_path}")
                # --------------------------------

            if args.save_model:
                model_path = f"/home/hp/conga-drl/kan/runs/{run_name}/{args.exp_name}.cleanrl_model"
                torch.save(agent.state_dict(), model_path)
                print(f"model saved to {model_path}")

                episodic_returns = evaluate(
                    model_path,
                    make_env,
                    args.env_id,
                    eval_episodes=20,
                    run_name=f"{run_name}-eval",
                    Model=Agent,
                    device=device,
                    gamma=args.gamma,
                    seed=args.seed + 1000,
                    k=k,
                    g=g,
                )
                for idx, episodic_return in enumerate(episodic_returns):
                    writer.add_scalar("/home/hp/conga-drl/kan/eval/episodic_return", episodic_return, idx)

                if args.upload_model:
                    from cleanrl_utils.huggingface import push_to_hub

                    repo_name = f"{args.env_id}-{args.exp_name}-seed{args.seed}"
                    repo_id = f"{args.hf_entity}/{repo_name}" if args.hf_entity else repo_name
                    push_to_hub(args, episodic_returns, repo_id, "PPO", f"runs/{run_name}", f"videos/{run_name}-eval")

            envs.close()
            writer.close()
