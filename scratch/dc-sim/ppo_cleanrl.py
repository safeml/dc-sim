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
import functools
import math

from torch.distributions import Dirichlet

# Checkpoints, normalization stats and TensorBoard logs are written here.
RUNS_DIR = os.path.expanduser("~/conga-drl/kan/runs")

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
    envs = gym.vector.AsyncVectorEnv([make_env(env_id, 0, capture_video, run_name, gamma, seed)])  # pass make_env via functools.partial for norm_obs / sim_args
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
    eval_episodes: int = 0
    """episodes of the stochastic policy on random traffic run after training, logged as eval/episodic_return
    (0: none; benchmarks use eval_policy.py)"""
    upload_model: bool = False
    """whether to upload the saved model to huggingface"""
    hf_entity: str = ""
    """the user or org name of the model repository from the Hugging Face Hub"""

    # Algorithm specific arguments
    env_id: str = "ns3-v0"
    """the id of the environment"""
    total_timesteps: int = 3000000
    """total timesteps of the experiments"""
    learning_rate: float = 1.5e-3
    """the learning rate of the optimizer"""
    num_envs: int = 16 #16
    """the number of parallel game environments"""
    num_steps: int = 200  # 200 steps of 0.3 s = END_TIME (60 s) in dc-sim.cc
    """the number of steps to run in each environment per policy rollout"""
    anneal_lr: bool = True
    """Toggle learning rate annealing for policy and value networks"""
    start_iteration: int = 1
    """the iteration to start training from (useful for resuming)"""
    gamma: float = 0.97
    """the discount factor gamma"""
    gae_lambda: float = 0.98
    """the lambda for the general advantage estimation"""
    num_minibatches: int = 4
    """the number of mini-batches"""
    update_epochs: int = 3
    """the K epochs to update the policy"""
    norm_adv: bool = True
    """Toggles advantages normalization"""
    clip_coef: float = 0.2
    """the surrogate clipping coefficient"""
    clip_vloss: bool = False
    """Toggles whether or not to use a clipped loss for the value function, as per the paper."""
    ent_coef: float = 0.0 #0.01 #0.0
    """coefficient of the entropy"""
    vf_coef: float = 0.5
    """coefficient of the value function"""
    max_grad_norm: float = 0.5
    """the maximum norm for the gradient clipping, applied separately to the actor and the critic"""
    target_kl: float = 0.03
    """early stop of the update epochs when the approximate KL exceeds this (joint over all splits)"""
    norm_reward: bool = True
    """normalize rewards with gym's NormalizeReward (episode returns are still logged raw)"""
    init_concentration: float = 5.0
    """Dirichlet total concentration per split; exploration SD of a split component is about sqrt(p(1-p)/(S+1))"""
    learn_concentration: bool = False
    """learn the concentration; with ent_coef 0 it drifts up and uses the KL budget"""
    agent: str = "score"
    """policy: 'score' (shared per-link score net on raw queues) or 'mlp' (Dirichlet MLP over the whole observation)"""
    score_hidden: int = 0
    """hidden width of the shared score net (0: linear in the two queue costs)"""
    score_ids: bool = False
    """give the score net one-hot leaf/destination/spine identities; off = queues only"""
    per_dest_action: bool = True
    """one split per (source, destination) leaf pair: passes --perDestAction=true to the simulator (action 48 at 4x4)"""
    n_leaf: int = 4
    """number of leaves, passed to the simulator as --leafCount and used to size the agent"""
    n_spine: int = 4
    """number of spines, passed to the simulator as --spineCount and used to size the agent"""
    n_server: int = 8
    """servers per leaf, passed to the simulator as --serverCount"""
    norm_obs: bool = False
    """gym NormalizeObservation (per env). Off for 'score', which scales raw inputs by constants; required for 'mlp'"""
    actor_lr_scale: float = 5.0
    """actor learning rate = learning_rate * actor_lr_scale (the critic keeps learning_rate); both are annealed"""
    per_pair_reward: bool = True
    """per-pair reward: each (source, destination) split is rewarded by -(its own unfinished flows)/100, read from
    the simulator's info, with its own value head and GAE; needs --per-dest-action and --agent score. The global reward
    (their sum plus intra-leaf flows) is still what is logged as the episodic return"""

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

def make_env(env_id, idx, capture_video, run_name, gamma, seed, norm_reward=True, norm_obs=True, sim_args=None):
    def thunk():
        os.sched_setaffinity(0, {idx % os.cpu_count()})  # Assign core based on seed
 
        if capture_video and idx == 0:
            # env = gym.make(env_id, render_mode="rgb_array")
            env = ns3env.Ns3Env(simSeed=seed + idx, simArgs=sim_args or {})
            wrapped_env = Ns3GymWrapper(env)
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        else:
            # env = gym.make(env_id)
            env = ns3env.Ns3Env(simSeed=seed + idx, simArgs=sim_args or {})
            wrapped_env = Ns3GymWrapper(env)
        #env = gym.wrappers.FlattenObservation(env)  # deal with dm_control's Dict observation space
        #env = gym.wrappers.RecordEpisodeStatistics(env)
        wrapped_env = gym.wrappers.RecordEpisodeStatistics(wrapped_env)
        #env = gym.wrappers.ClipAction(env)
        # wrapped_env = gym.wrappers.ClipAction(wrapped_env)
        #env = gym.wrappers.NormalizeObservation(env)
        if norm_obs:
            wrapped_env = gym.wrappers.NormalizeObservation(wrapped_env)
        #env = gym.wrappers.TransformObservation(env, lambda obs: np.clip(obs, -10, 10))
        #env = gym.wrappers.NormalizeReward(env, gamma=gamma)
        # NormalizeReward sits outside RecordEpisodeStatistics, so logged episode returns stay raw
        if norm_reward:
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
                # "ret_mean": ret_rms.mean,
                # "ret_var": ret_rms.var,
                # "ret_count": ret_rms.count,
            }

        def load_normalization(data):
            obs_rms, ret_rms = get_normalization()
            obs_rms.mean = data["obs_mean"]
            obs_rms.var = data["obs_var"]
            obs_rms.count = data["obs_count"]
            # ret_rms.mean = data["ret_mean"]
            # ret_rms.var = data["ret_var"]
            # ret_rms.count = data["ret_count"]

        wrapped_env.get_normalization = get_normalization
        wrapped_env.save_normalization = save_normalization
        wrapped_env.load_normalization = load_normalization

        return wrapped_env

    return thunk


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


# class Agent(nn.Module):
#     def __init__(self, envs):
#         super().__init__()
#         self.critic = nn.Sequential(
#             layer_init(nn.Linear(np.array(envs.single_observation_space.shape).prod(), 64)),
#             nn.Tanh(),
#             layer_init(nn.Linear(64, 64)),
#             nn.Tanh(),
#             layer_init(nn.Linear(64, 1), std=1.0),
#         )
#         self.actor_mean = nn.Sequential(
#             layer_init(nn.Linear(np.array(envs.single_observation_space.shape).prod(), 64)),
#             nn.Tanh(),
#             layer_init(nn.Linear(64, 64)),
#             nn.Tanh(),
#             layer_init(nn.Linear(64, np.prod(envs.single_action_space.shape)), std=0.01),
#         )
#         self.actor_logstd = nn.Parameter(torch.zeros(1, np.prod(envs.single_action_space.shape)))

#         # self.actor_mean = layer_init(nn.Linear(init_layer_size, action_layer_size), std=0.01)
#         # self.critic = layer_init(nn.Linear(init_layer_size, 1), std=1.0)

#         #self.critic = nn.Sequential(
#         #    layer_init(nn.Linear(np.array(envs.single_observation_space.shape).prod(), 64)),
#         #    nn.Tanh(),
#         #    layer_init(nn.Linear(64, 64)),
#         #    nn.Tanh(),
#         #    layer_init(nn.Linear(64, 1), std=1.0),
#         #)

#         #self.actor_logstd = nn.Parameter(torch.zeros(1, action_layer_size))

#     def get_value(self, x):
#         return self.critic.forward(x)

#     def get_action_and_value(self, x, action=None):
#         action_mean = self.actor_mean.forward(x)
#         action_logstd = self.actor_logstd.expand_as(action_mean)
#         action_std = torch.exp(action_logstd)
#         probs = Normal(action_mean, action_std)
#         if action is None:
#             action = probs.sample()
#         return action, probs.log_prob(action).sum(1), probs.entropy().sum(1), self.critic.forward(x)

class Agent(nn.Module):
    """Dirichlet split policy, one distribution per source leaf.

    The mean split comes from a softmax over the actor output, and a learned per-leaf total concentration S
    sets the exploration noise independently of the mean: alpha = S * mean. The actor reads only the first
    n_actor_obs observation values (CE, queues, last action); the critic reads the whole observation,
    including the critic-only extras that the simulator appends (load, unfinished flows).
    """
    MEAN_MIX = 0.04                       # mean = (1-MIX)*softmax + MIX/S: every spine keeps at least 1% share
    LOG_CONC_MIN = math.log(4.0)
    LOG_CONC_MAX = math.log(400.0)

    def __init__(self, envs, init_concentration=30.0, n_leaf=4, n_spine=4):
        super().__init__()

        self.n_leaf = n_leaf
        self.n_spine = n_spine

        obs_dim = int(np.array(envs.single_observation_space.shape).prod())
        # CE per leaf pair and uplink + queues at both ends of each leaf-spine link + last action (1 link per pair)
        self.n_actor_obs = self.n_leaf * (self.n_leaf - 1) * self.n_spine + 3 * self.n_leaf * self.n_spine
        assert obs_dim >= self.n_actor_obs, f"observation {obs_dim} shorter than actor input {self.n_actor_obs}"

        # Critic (full observation)
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )

        # Actor: logits of the mean split (small init, so the policy starts at uniform)
        self.actor_logits = nn.Sequential(
            layer_init(nn.Linear(self.n_actor_obs, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, self.n_leaf * self.n_spine), std=0.01),
        )
        # Learned total concentration per leaf, in log space
        self.log_conc = nn.Parameter(torch.full((self.n_leaf,), math.log(init_concentration)))

    def actor_parameters(self):
        return list(self.actor_logits.parameters()) + [self.log_conc]

    def critic_parameters(self):
        return list(self.critic.parameters())

    def concentration(self):
        return torch.exp(torch.clamp(self.log_conc, self.LOG_CONC_MIN, self.LOG_CONC_MAX))

    def mean_split(self, x):
        logits = self.actor_logits(x[..., :self.n_actor_obs]).view(-1, self.n_leaf, self.n_spine)
        return (1.0 - self.MEAN_MIX) * torch.softmax(logits, dim=-1) + self.MEAN_MIX / self.n_spine

    def _dist(self, x):
        mean = self.mean_split(x)
        alpha = self.concentration().view(1, self.n_leaf, 1) * mean
        return Dirichlet(alpha), mean

    def leaf_split(self, x):
        return self.mean_split(x)

    def get_value(self, x):
        return self.critic(x).squeeze(-1)

    def act(self, x, deterministic=False):
        dist, mean = self._dist(x)
        action = mean if deterministic else dist.sample()
        return action.reshape(action.shape[0], -1)

    def get_action_and_value(self, x, action=None):
        dist, _ = self._dist(x)
        if action is None:
            action = dist.sample()
            # keep samples strictly inside the simplex so log_prob stays finite
            action = torch.clamp(action, min=1e-6)
            action = action / action.sum(dim=-1, keepdim=True)
        else:
            # PPO buffer gives [batch, L*S]
            action = action.view(-1, self.n_leaf, self.n_spine)

        logprob = dist.log_prob(action).sum(dim=1)   # sum the independent leaf distributions
        entropy = dist.entropy().sum(dim=1)
        action_flat = action.reshape(action.shape[0], -1)
        return action_flat, logprob, entropy, self.critic(x).squeeze(-1)


class ScoreAgent(nn.Module):
    """Shared-weight score policy.

    One small net scores every (split, spine) pair from that link's queues, scaled by a constant (no running
    normalization). With use_ids (off by default) it also gets one-hot identities
    of the source leaf, the destination leaf (per-destination mode) and the spine; without them the actor sees only
    queues, so it can avoid the slow leaf0-spine0 link only by reacting to its queues. The same weights
    serve all L*S (or L(L-1)*S) pairs, so every pair in every step trains them. CE values and the previous action are
    not actor inputs. A split is a Dirichlet with mean 0.96*softmax(scores)+0.04/S and a fixed total concentration.
    The critic reads log1p of the whole raw observation.

    Observation layout: L(L-1)S CE values (4x4: 0..47), queues at q_start + (leaf*S + spine)*2 = [leaf uplink,
    spine downlink to that leaf] with q_start = L(L-1)S (4x4: 48..79), last action, then the critic-only extras.
    One link per leaf-spine pair is assumed.
    """
    MEAN_MIX = 0.04
    Q_SCALE = 50.0                         # packets; queue means ~13, p95 ~100
    LOG_CONC_MIN = math.log(4.0)
    LOG_CONC_MAX = math.log(400.0)

    def __init__(self, envs, init_concentration=12.0, learn_concentration=False, hidden=16, use_ids=False,
                 per_split=False, n_leaf=4, n_spine=4):
        super().__init__()
        self.n_leaf = n_leaf
        self.n_spine = n_spine
        L, S = self.n_leaf, self.n_spine
        self.q_start = L * (L - 1) * S   # the queue block follows the CE block
        obs_dim = int(np.array(envs.single_observation_space.shape).prod())
        act_dim = int(np.array(envs.single_action_space.shape).prod())
        self.per_dest = act_dim == L * (L - 1) * S
        assert self.per_dest or act_dim == L * S, f"unexpected action size {act_dim}"
        self.n_group = L * (L - 1) if self.per_dest else L
        if self.per_dest:
            src = [i for i in range(L) for d in range(L) if d != i]
            dst = [d for i in range(L) for d in range(L) if d != i]
        else:
            src, dst = list(range(L)), list(range(L))
        self.register_buffer("src_idx", torch.tensor(src))
        self.register_buffer("dst_idx", torch.tensor(dst))
        eye_l, eye_s = torch.eye(L), torch.eye(S)
        ids = []
        for g in range(self.n_group):
            row = []
            for k in range(S):
                f = [eye_l[src[g]]] + ([eye_l[dst[g]]] if self.per_dest else []) + [eye_s[k]]
                row.append(torch.cat(f) if use_ids else torch.zeros(0))
            ids.append(torch.stack(row))
        self.register_buffer("id_feat", torch.stack(ids))           # [G, S, n_id], n_id = 0 without use_ids
        n_feat = 2 + self.id_feat.shape[-1]

        # score = linear term + small MLP, both zero at init (policy starts at uniform)
        self.score_lin = nn.Linear(n_feat, 1)
        nn.init.zeros_(self.score_lin.weight)
        nn.init.zeros_(self.score_lin.bias)
        # hidden 0: linear score only (2 queue weights + an unused bias without identities)
        self.score_mlp = nn.Sequential(
            layer_init(nn.Linear(n_feat, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, 1), std=0.0),
        ) if hidden > 0 else None
        # per_split: one value per split (per-pair rewards), and log-probabilities per split instead of their sum
        self.per_split = per_split
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, self.n_group if per_split else 1), std=1.0),
        )
        self.log_conc = nn.Parameter(torch.full((self.n_group,), math.log(init_concentration)),
                                     requires_grad=learn_concentration)

    def actor_parameters(self):
        mlp = list(self.score_mlp.parameters()) if self.score_mlp is not None else []
        return list(self.score_lin.parameters()) + mlp + [self.log_conc]

    def critic_parameters(self):
        return list(self.critic.parameters())

    def concentration(self):
        return torch.exp(torch.clamp(self.log_conc, self.LOG_CONC_MIN, self.LOG_CONC_MAX))

    def queue_cost(self, x):
        """Raw queue features per (group, spine): uplink of the source leaf, downlink to the destination
        (per-source mode: mean downlink to the other leaves). Returns two [B, G, S] tensors in packets."""
        L, S = self.n_leaf, self.n_spine
        q = x[:, self.q_start:self.q_start + 2 * L * S].reshape(-1, L, S, 2)
        up, down = q[..., 0], q[..., 1]
        up_g = up[:, self.src_idx]
        if self.per_dest:
            down_g = down[:, self.dst_idx]
        else:
            down_g = (down.sum(dim=1, keepdim=True) - down) / (L - 1)
        return up_g, down_g

    def scores(self, x):
        up, down = self.queue_cost(x)
        f = torch.cat([(up / self.Q_SCALE).unsqueeze(-1), (down / self.Q_SCALE).unsqueeze(-1),
                       self.id_feat.expand(x.shape[0], -1, -1, -1)], dim=-1)
        out = self.score_lin(f)
        if self.score_mlp is not None:
            out = out + self.score_mlp(f)
        return out.squeeze(-1)  # [B, G, S]

    def mean_split(self, x):
        return (1.0 - self.MEAN_MIX) * torch.softmax(self.scores(x), dim=-1) + self.MEAN_MIX / self.n_spine

    def leaf_split(self, x):
        """[B, L, S]: per source leaf, averaged over destinations in per-destination mode."""
        m = self.mean_split(x)
        return m.view(m.shape[0], self.n_leaf, -1, self.n_spine).mean(dim=2)

    def _dist(self, x):
        mean = self.mean_split(x)
        alpha = self.concentration().view(1, self.n_group, 1) * mean
        return Dirichlet(alpha), mean

    def get_value(self, x):
        v = self.critic(torch.log1p(torch.clamp(x, min=0.0)))
        return v if self.per_split else v.squeeze(-1)                 # [B, G] or [B]

    def act(self, x, deterministic=False):
        dist, mean = self._dist(x)
        action = mean if deterministic else dist.sample()
        return action.reshape(action.shape[0], -1)

    def get_action_and_value(self, x, action=None):
        dist, _ = self._dist(x)
        if action is None:
            action = dist.sample()
            action = torch.clamp(action, min=1e-6)
            action = action / action.sum(dim=-1, keepdim=True)
        else:
            action = action.view(-1, self.n_group, self.n_spine)
        logprob = dist.log_prob(action)                                # [B, G]
        if not self.per_split:
            logprob = logprob.sum(dim=1)
        entropy = dist.entropy().sum(dim=1)
        return action.reshape(action.shape[0], -1), logprob, entropy, self.get_value(x)


def make_agent(envs, args):
    if args.agent == "score":
        return ScoreAgent(envs, args.init_concentration, args.learn_concentration, args.score_hidden, args.score_ids,
                          per_split=getattr(args, "per_pair_reward", False), n_leaf=args.n_leaf, n_spine=args.n_spine)
    if args.agent == "mlp":
        return Agent(envs, args.init_concentration, n_leaf=args.n_leaf, n_spine=args.n_spine)
    raise ValueError(f"unknown agent {args.agent}")


def split_half_cosine(agent, b_obs, b_actions, b_advantages, num_steps, num_envs, shuffle=False, queue_dirs=None):
    """Cosine between the policy gradient (at ratio 1) of envs 0..n/2-1 and that of envs n/2..n-1.
    The gradient lives in a low-dimensional subspace at first, so a single value is noisy (SD ~0.2 even for
    random advantages); compare its average over iterations with the shuffle=True null (advantages permuted).
    Average near the null: the gradient is noise and a larger learning rate cannot help."""
    adv = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)
    if shuffle:
        adv = adv[torch.randperm(len(adv), device=adv.device)]
    env_of = torch.arange(num_steps * num_envs, device=b_obs.device) % num_envs   # buffers are [step, env] flattened
    params = [p for p in agent.actor_parameters() if p.requires_grad]
    grads = []
    for half in (env_of < num_envs // 2, env_of >= num_envs // 2):
        _, lp, _, _ = agent.get_action_and_value(b_obs[half], b_actions[half])
        g = torch.autograd.grad(-(adv[half] * lp).mean(), params, allow_unused=True)   # lp [n] or [n, G] like adv
        grads.append(torch.cat([(gi if gi is not None else torch.zeros_like(p)).flatten() for gi, p in zip(g, params)]))
        if queue_dirs is not None and hasattr(agent, "score_lin"):
            # update direction (minus the gradient) of the linear weights on the uplink and downlink queue features;
            # learning to avoid queues means both go negative, in both halves
            gl = g[[i for i, p in enumerate(params) if p is agent.score_lin.weight][0]]
            queue_dirs.append((-gl[0, :2]).tolist())
    return float(torch.nn.functional.cosine_similarity(grads[0], grads[1], dim=0))


class PairRewardNorm:
    """Scales the per-pair rewards like gym's NormalizeReward: divides by the running SD of the discounted per-pair
    return, one statistic shared by all pairs and envs (no mean subtraction)."""

    def __init__(self, num_envs, n_pair, gamma, eps=1e-8):
        self.ret = np.zeros((num_envs, n_pair))
        self.gamma, self.eps = gamma, eps
        self.count, self.mean, self.var = 1e-4, 0.0, 1.0

    def __call__(self, r, done):
        self.ret = self.ret * self.gamma + r
        x = self.ret.reshape(-1)
        b_mean, b_var, b_n = x.mean(), x.var(), x.size
        delta, tot = b_mean - self.mean, self.count + b_n
        self.mean += delta * b_n / tot
        self.var = (self.var * self.count + b_var * b_n + delta ** 2 * self.count * b_n / tot) / tot
        self.count = tot
        self.ret[done.astype(bool)] = 0.0
        return r / np.sqrt(self.var + self.eps)


def pair_rewards_from_infos(infos, next_done, num_envs, n_pair):
    """[num_envs, n_pair] raw per-pair rewards -(unfinished)/100; the last step of an episode is in final_info."""
    out = np.zeros((num_envs, n_pair))
    for i in range(num_envs):
        src = None
        if next_done[i] and "final_info" in infos and infos["final_info"][i] is not None:
            src = infos["final_info"][i].get("pair_unfinished")
        elif "pair_unfinished" in infos and infos.get("_pair_unfinished", np.ones(num_envs, bool))[i]:
            src = infos["pair_unfinished"][i]
        if src is None:
            raise RuntimeError(f"env {i}: no pair_unfinished in the step info (simulator built without per-pair counts?)")
        out[i] = -np.asarray(src, dtype=np.float64) / 100.0
    return out


def slow_link_contrast(agent, b_obs):
    """(spine0 share - mean share of spines 1..S-1) on splits that touch the slow leaf0-spine0 link (source or
    destination leaf 0 per destination, source leaf 0 per leaf), minus the same on the other splits; and the mean SD
    of the shares of the symmetric spines 1..S-1 (their noise level, nan with 2 spines). Learning the slow link:
    contrast clearly below 0 and larger in size than the spread. With 2 leaves per destination every split touches
    leaf 0, so the first term is reported alone."""
    if not hasattr(agent, "src_idx"):
        return float("nan"), float("nan")
    m = agent.mean_split(b_obs).mean(dim=0)                        # [G, S]
    d = m[:, 0] - m[:, 1:].mean(dim=1)
    slow = agent.src_idx == 0
    if agent.per_dest:
        slow = slow | (agent.dst_idx == 0)
    spread = float(m[:, 1:].std(dim=1).mean()) if m.shape[1] > 2 else float("nan")
    if not bool((~slow).any()):
        return float(d.mean()), spread
    return float(d[slow].mean() - d[~slow].mean()), spread


def queue_slope(agent, b_obs):
    """Pooled slope of a split's share against its raw queue cost (uplink + downlink, packets); needs raw obs.
    A net fitted to the scripted softmin with beta 0.05 gives about -0.0018 (per leaf) and -0.0014 (per destination)."""
    if not hasattr(agent, "queue_cost"):
        return float("nan")
    up, down = agent.queue_cost(b_obs)
    cost = (up + down).flatten()
    share = agent.mean_split(b_obs).flatten()
    c = cost - cost.mean()
    return float((c * (share - share.mean())).sum() / (c.pow(2).sum() + 1e-8))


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
    if args.agent == "mlp" and not args.norm_obs:
        print("agent 'mlp' needs normalized observations: turning --norm-obs on")
        args.norm_obs = True
    assert args.n_leaf >= 2 and args.n_spine >= 2, "need at least 2 leaves and 2 spines"
    sim_args = {"--leafCount": args.n_leaf, "--spineCount": args.n_spine, "--serverCount": args.n_server}
    if args.per_dest_action:
        sim_args["--perDestAction"] = "true"
    if args.per_pair_reward:
        assert args.per_dest_action and args.agent == "score", "--per-pair-reward needs --per-dest-action and --agent score"
    #create vector env
    #vector_env = gym.vector.make(args.env_id, num_envs=args.num_envs)

    k_values = [2]
    g_values = [3]

    for k in k_values:
        for g in g_values:
            # run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}__k{k}_g{g}_KAN"
            # topology and process id keep runs started in the same second in separate folders
            run_name = (f"{args.env_id}__{args.exp_name}__{args.seed}__{time.strftime('%y-%m-%d-%H_%M_%S')}"
                        f"__{args.n_leaf}x{args.n_spine}_p{os.getpid()}")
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
            writer = SummaryWriter(f"{RUNS_DIR}/{run_name}") # TODO make sure this path exists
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
                [make_env(args.env_id, i, args.capture_video, run_name, args.gamma, args.seed, args.norm_reward, args.norm_obs, sim_args) for i in range(args.num_envs)]
            )
            assert isinstance(envs.single_action_space, gym.spaces.Box), "only continuous action space is supported"
            # gym contract (1 link per leaf-spine pair, critic extras on): CE, queues, previous action, 2 extras
            L, S = args.n_leaf, args.n_spine
            exp_act = L * (L - 1) * S if args.per_dest_action else L * S
            exp_obs = L * (L - 1) * S + 2 * L * S + exp_act + 2
            got_obs, got_act = int(np.prod(envs.single_observation_space.shape)), int(np.prod(envs.single_action_space.shape))
            assert (got_obs, got_act) == (exp_obs, exp_act), \
                f"simulator reports obs {got_obs} / action {got_act}, expected {exp_obs} / {exp_act} for {L} leaves x {S} spines"
            #envs = vector_env
            agent = make_agent(envs, args).to(device)
            print(f"Agent {type(agent).__name__}: obs {envs.single_observation_space.shape} action {envs.single_action_space.shape}, "
                  f"{sum(p.numel() for p in agent.actor_parameters())} actor / {sum(p.numel() for p in agent.critic_parameters())} critic parameters")
            # two parameter groups (critic, actor), both annealed
            # actor parameters get learning_rate * actor_lr_scale; annealing below scales every group
            actor_ids = {id(p) for p in agent.actor_parameters()}
            groups = [{"params": [p for p in agent.parameters() if id(p) not in actor_ids], "lr_scale": 1.0},
                      {"params": [p for p in agent.parameters() if id(p) in actor_ids], "lr_scale": args.actor_lr_scale}]
            for g in groups:
                g["lr"] = args.learning_rate * g["lr_scale"]
            optimizer = optim.Adam(groups, lr=args.learning_rate, eps=1e-5)

            # --- LOADING EXISTING MODEL ---
            if args.load_model != "":
                agent.load_state_dict(torch.load(args.load_model, map_location=device))
                print(f"Successfully loaded model from: {args.load_model}")
            # ------------------------------


            # ALGO Logic: Storage setup
            obs = torch.zeros((args.num_steps, args.num_envs) + envs.single_observation_space.shape).to(device)
            actions = torch.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape).to(device)
            # per-pair reward: rewards, values, log-probabilities and advantages get a trailing split dimension
            G = (agent.n_group,) if args.per_pair_reward else ()
            logprobs = torch.zeros((args.num_steps, args.num_envs) + G).to(device)
            rewards = torch.zeros((args.num_steps, args.num_envs) + G).to(device)
            dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
            values = torch.zeros((args.num_steps, args.num_envs) + G).to(device)
            pair_norm = PairRewardNorm(args.num_envs, agent.n_group, args.gamma) if args.per_pair_reward else None
            pair_raw_sum = 0.0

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
                    for g in optimizer.param_groups:
                        g["lr"] = lrnow * g["lr_scale"]

                for step in range(0, args.num_steps):
                    global_step += args.num_envs
                    obs[step] = next_obs
                    dones[step] = next_done

                    # ALGO LOGIC: action logic
                    with torch.no_grad():
                        action, logprob, _, value = agent.get_action_and_value(next_obs)
                        values[step] = value if args.per_pair_reward else value.flatten()
                    actions[step] = action
                    logprobs[step] = logprob

                    # TRY NOT TO MODIFY: execute the game and log data.
                    next_obs, reward, terminations, truncations, infos = envs.step(action.cpu().numpy())
                    next_done = np.logical_or(terminations, truncations)
                    if args.per_pair_reward:
                        pr = pair_rewards_from_infos(infos, next_done, args.num_envs, agent.n_group)
                        pair_raw_sum += pr.sum()
                        rewards[step] = torch.tensor(pair_norm(pr, next_done), dtype=torch.float32).to(device)
                    else:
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
                                writer.add_scalar("charts/episodic_length", info["episode"]["l"], global_step)

                                # Log episode-wide averages
                                if episode_stats[i]["count"] > 0:
                                    for key, total in episode_stats[i]["sum"].items():
                                        avg = total / episode_stats[i]["count"]
                                        writer.add_scalar(f"network_avg/{key}", avg, global_step)

                                    # Reset for next episode
                                    episode_stats[i] = {"sum": {}, "count": 0}

                        writer.add_scalar("charts/episodic_return", np.median(reward_mean), global_step) # TODO verify location

                # bootstrap value if not done
                with torch.no_grad():
                    next_value = agent.get_value(next_obs) if args.per_pair_reward else agent.get_value(next_obs).reshape(1, -1)
                    advantages = torch.zeros_like(rewards).to(device)
                    lastgaelam = 0
                    for t in reversed(range(args.num_steps)):
                        if t == args.num_steps - 1:
                            nextnonterminal = 1.0 - next_done
                            nextvalues = next_value
                        else:
                            nextnonterminal = 1.0 - dones[t + 1]
                            nextvalues = values[t + 1]
                        if args.per_pair_reward:
                            nextnonterminal = nextnonterminal.unsqueeze(-1)
                        delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                        advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
                    returns = advantages + values

                # flatten the batch
                b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
                b_logprobs = logprobs.reshape((-1,) + G)
                b_actions = actions.reshape((-1,) + envs.single_action_space.shape)
                b_advantages = advantages.reshape((-1,) + G)
                b_returns = returns.reshape((-1,) + G)
                b_values = values.reshape((-1,) + G)

                # Diagnostics on the fresh batch, before the update
                q_dirs = []
                grad_cos = split_half_cosine(agent, b_obs, b_actions, b_advantages, args.num_steps, args.num_envs, queue_dirs=q_dirs)
                grad_cos_null = split_half_cosine(agent, b_obs, b_actions, b_advantages, args.num_steps, args.num_envs, shuffle=True)
                with torch.no_grad():
                    q_slope = queue_slope(agent, b_obs) if not args.norm_obs else float("nan")

                # Optimizing the policy and value network
                b_inds = np.arange(args.batch_size)
                clipfracs = []
                actor_grad_norms, critic_grad_norms = [], []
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
                            lr_joint = logratio.sum(dim=-1) if args.per_pair_reward else logratio
                            old_approx_kl = (-lr_joint).mean()
                            approx_kl = ((lr_joint.exp() - 1) - lr_joint).mean()
                            clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]

                        mb_advantages = b_advantages[mb_inds]
                        if args.norm_adv:
                            mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                        # Policy loss
                        pg_loss1 = -mb_advantages * ratio
                        pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                        pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                        # Value loss
                        newvalue = newvalue.view(b_returns[mb_inds].shape)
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
                        # clip actor and critic separately, so the larger value-loss gradient does not use up the policy's budget
                        actor_grad_norms.append(nn.utils.clip_grad_norm_(agent.actor_parameters(), args.max_grad_norm).item())
                        critic_grad_norms.append(nn.utils.clip_grad_norm_(agent.critic_parameters(), args.max_grad_norm).item())
                        optimizer.step()

                    if args.target_kl is not None and approx_kl > args.target_kl:
                        break

                y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
                var_y = np.var(y_true)
                explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

                # TRY NOT TO MODIFY: record rewards for plotting purposes
                # TODO update paths
                writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
                writer.add_scalar("charts/actor_learning_rate", optimizer.param_groups[1]["lr"], global_step)
                writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
                writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
                writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
                writer.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_step)
                writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
                writer.add_scalar("losses/clipfrac", np.mean(clipfracs), global_step)
                writer.add_scalar("losses/explained_variance", explained_var, global_step)
                writer.add_scalar("losses/actor_grad_norm", np.mean(actor_grad_norms), global_step)
                writer.add_scalar("losses/critic_grad_norm", np.mean(critic_grad_norms), global_step)
                writer.add_scalar("losses/update_epochs_done", epoch + 1, global_step)
                writer.add_scalar("policy/grad_cosine_split_half", grad_cos, global_step)
                writer.add_scalar("policy/grad_cosine_null", grad_cos_null, global_step)
                writer.add_scalar("policy/queue_slope", q_slope, global_step)
                if args.per_pair_reward:
                    writer.add_scalar("charts/pair_reward_raw_sum", pair_raw_sum, global_step)
                    writer.add_scalar("charts/pair_reward_scale", float(np.sqrt(pair_norm.var + pair_norm.eps)), global_step)
                    pair_raw_sum = 0.0
                q_ok = float("nan")
                if len(q_dirs) == 2:
                    for h in range(2):
                        writer.add_scalar(f"policy/queue_dir_up_half{h}", q_dirs[h][0], global_step)
                        writer.add_scalar(f"policy/queue_dir_down_half{h}", q_dirs[h][1], global_step)
                    # 1 when both halves push the summed queue weight down (towards avoiding queues)
                    q_ok = float(all(q_dirs[h][0] + q_dirs[h][1] < 0 for h in range(2)))
                    writer.add_scalar("policy/queue_dir_both_correct", q_ok, global_step)
                with torch.no_grad():
                    slow_c, sym_spread = slow_link_contrast(agent, b_obs)
                    q_w = agent.score_lin.weight[0, :2].tolist() if hasattr(agent, "score_lin") else [float("nan")] * 2
                writer.add_scalar("policy/slow_link_contrast", slow_c, global_step)
                writer.add_scalar("policy/symmetric_spine_spread", sym_spread, global_step)
                writer.add_scalar("policy/queue_weight_up", q_w[0], global_step)
                writer.add_scalar("policy/queue_weight_down", q_w[1], global_step)
                with torch.no_grad():
                    conc = agent.concentration().view(agent.n_leaf, -1).mean(dim=1).cpu().numpy()   # per source leaf
                    mean_split = agent.leaf_split(b_obs).mean(dim=0).cpu().numpy()   # [leaf, spine], averaged over the batch
                for li in range(agent.n_leaf):
                    writer.add_scalar(f"policy/concentration_leaf{li}", conc[li], global_step)
                    for si in range(agent.n_spine):
                        writer.add_scalar(f"policy/mean_split_l{li}_s{si}", mean_split[li, si], global_step)
                print(f"POLICY leaf0 split {np.round(mean_split[0], 3).tolist()} concentration {np.round(conc, 1).tolist()} "
                      f"grad_cos {grad_cos:.3f} (null {grad_cos_null:.3f}) queue_slope {q_slope:.5f} "
                      f"qdir_ok {q_ok:.0f} qw {np.round(q_w, 3).tolist()} slow_contrast {slow_c:.4f} spread {sym_spread:.4f}")
                print("SPS:", int(global_step / (time.time() - start_time)))
                writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)

                # writer.add_scalar("charts/action_std", agent.actor_logstd.exp().mean().item(), global_step)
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
                    os.makedirs(f"{RUNS_DIR}/{run_name}", exist_ok=True)

                    # Save a timestamped checkpoint
                    checkpoint_path = f"{RUNS_DIR}/{run_name}/{args.exp_name}_iter_{iteration}.cleanrl_model"
                    torch.save(agent.state_dict(), checkpoint_path)

                    # Also save as 'latest' for easy recovery
                    latest_path = f"{RUNS_DIR}/{run_name}/{args.exp_name}_latest.cleanrl_model"
                    torch.save(agent.state_dict(), latest_path)

                    norm_path = f"{RUNS_DIR}/{run_name}/{args.exp_name}_norm.pkl"
                    # Save normalization stats
                    # obs_rms, return_rms = get_normalization_stats(envs)
                    
                    if args.norm_obs:   # the score agent reads raw observations, so it has no norm file
                        obs_rms, return_rms = envs.call("get_normalization")[0]
                        # data = envs.call("save_normalization")[0]
                        with open(norm_path, "wb") as f:
                            pickle.dump({
                                "obs_mean": obs_rms.mean,
                                "obs_var": obs_rms.var,
                                "obs_count": obs_rms.count,
                                # "ret_mean": return_rms.mean,
                                # "ret_var": return_rms.var,
                                # "ret_count": return_rms.count,
                            }, f)

                    print(f"Iteration {iteration}: Model saved to {checkpoint_path}")
                # --------------------------------

            if args.save_model:
                model_path = f"{RUNS_DIR}/{run_name}/{args.exp_name}.cleanrl_model"
                torch.save(agent.state_dict(), model_path)
                print(f"model saved to {model_path}")

                episodic_returns = []
                if args.eval_episodes > 0:
                    episodic_returns = evaluate(
                        model_path,
                        functools.partial(make_env, norm_obs=args.norm_obs, sim_args=sim_args),
                        args.env_id,
                        eval_episodes=args.eval_episodes,
                        run_name=f"{run_name}-eval",
                        Model=lambda e: make_agent(e, args),
                        device=device,
                        gamma=args.gamma,
                        seed=args.seed + 1000,
                        k=k,
                        g=g,
                    )
                    for idx, episodic_return in enumerate(episodic_returns):
                        writer.add_scalar("eval/episodic_return", episodic_return, idx)

                if args.upload_model:
                    from cleanrl_utils.huggingface import push_to_hub

                    repo_name = f"{args.env_id}-{args.exp_name}-seed{args.seed}"
                    repo_id = f"{args.hf_entity}/{repo_name}" if args.hf_entity else repo_name
                    push_to_hub(args, episodic_returns, repo_id, "PPO", f"runs/{run_name}", f"videos/{run_name}-eval")

            envs.close()
            writer.close()
