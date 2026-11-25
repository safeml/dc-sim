"""Run a trained checkpoint's deterministic policy (the Dirichlet mean) on a traffic trace, episode after episode.

The agent class and the topology are read from the checkpoint:
  - ScoreAgent (linear or MLP queue score, per-leaf or per-destination splits): raw observations, no norm file;
  - Agent with a learned concentration (log_conc, per-leaf MLP policy): needs its norm file;
  - the older softplus-Dirichlet Agent (hp_* models): needs its norm file, defined below.
ScoreAgent and the log_conc Agent are imported from ppo_cleanrl.py, which must sit next to this script.
For benchmarks (one episode per process, runs in parallel) use eval_policy.py through run_one.sh.
"""
import argparse
import os
import pickle

import gym
import numpy as np
import torch
import torch.nn as nn
from ns3gym import ns3env
from torch.distributions import Dirichlet

NUM_STEPS = 200  # steps of 0.3 s per episode: must match END_TIME (60 s) and statsIntervalVal in dc-sim.cc


class Ns3GymWrapper(gym.Env):
    """Makes the ns-3 gym env follow the gym 0.26 API: step() returns (obs, reward, terminated, truncated, info)
    and reset() returns (obs, info)."""
    def __init__(self, env):
        super().__init__()
        self.env = env
        self.observation_space = env.observation_space
        self.action_space = env.action_space

    def step(self, action):
        result = self.env.step(action)
        if len(result) == 4:      # old API: obs, reward, done, info
            obs, reward, terminated, info = result
            truncated = False
        elif len(result) == 5:
            obs, reward, terminated, truncated, info = result
        else:
            raise ValueError(f"Unexpected step() return length: {len(result)}")
        if not isinstance(info, dict):
            info = {"message": str(info)}
        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        obs = result[0] if isinstance(result, tuple) else result
        return obs, {}

    def render(self, mode="human"):
        return self.env.render(mode=mode)

    def close(self):
        return self.env.close()


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class Agent(nn.Module):
    """Older softplus-Dirichlet policy (hp_* models): one Dirichlet per source leaf over the spines,
    alpha = softplus(actor output) + 1, capped at 100. Only the deterministic action is used here."""
    def __init__(self, envs, n_leaf=4, n_spine=4):
        super().__init__()
        self.n_leaf = n_leaf
        self.n_spine = n_spine
        obs_dim = np.array(envs.single_observation_space.shape).prod()
        # the critic is not used for evaluation, but its weights are part of the checkpoint
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )
        self.actor_alpha = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, self.n_leaf * self.n_spine), std=0.01),
        )

    def act(self, x, deterministic=False):
        alpha = torch.nn.functional.softplus(self.actor_alpha(x)) + 1.0
        alpha = torch.clamp(alpha, max=100).view(-1, self.n_leaf, self.n_spine)
        action = alpha / alpha.sum(dim=-1, keepdim=True) if deterministic else Dirichlet(alpha).sample()
        return action.view(action.shape[0], -1)


def make_env(flow_path, per_dest, n_leaf, n_spine, n_server, write_flow_xml, critic_extras=True):
    def thunk():
        sim_args = {"--enableFlowFile": "true", "--flowFile": flow_path,
                    "--writeFlowXml": "true" if write_flow_xml else "false",
                    "--criticExtras": "true" if critic_extras else "false",
                    "--leafCount": n_leaf, "--spineCount": n_spine, "--serverCount": n_server}
        if per_dest:
            sim_args["--perDestAction"] = "true"
        env = Ns3GymWrapper(ns3env.Ns3Env(stepTime=0.3, simArgs=sim_args))
        return gym.wrappers.RecordEpisodeStatistics(env)   # episodic return in final_info
    return thunk


def infer_topology(state_dict):
    """(n_leaf, n_spine, per_dest) from the shapes in a checkpoint."""
    if "score_lin.weight" in state_dict:        # ScoreAgent: buffers src_idx / dst_idx [G], id_feat [G, S, n_id]
        src, dst = state_dict["src_idx"], state_dict["dst_idx"]
        # per source leaf the two index lists are both 0..L-1; per destination they differ
        return int(src.max()) + 1, state_dict["id_feat"].shape[1], not torch.equal(src, dst)
    if "log_conc" in state_dict:                # log_conc Agent: one concentration per leaf, L*S logits
        n_leaf = state_dict["log_conc"].shape[0]
        return n_leaf, state_dict["actor_logits.4.weight"].shape[0] // n_leaf, False
    # older Agent: action L*S, observation L(L-1)S + 3LS = (L+2) * action, plus 2 with the critic extras
    act, obs = state_dict["actor_alpha.4.weight"].shape[0], state_dict["actor_alpha.0.weight"].shape[1]
    n_leaf = (obs if obs % act == 0 else obs - 2) // act - 2
    return n_leaf, act // n_leaf, False


def build_agent(state_dict, envs, n_leaf, n_spine):
    if "score_lin.weight" in state_dict:
        from ppo_cleanrl import ScoreAgent
        return ScoreAgent(envs, use_ids=state_dict["score_lin.weight"].shape[1] > 2,
                          hidden=16 if "score_mlp.0.weight" in state_dict else 0,
                          per_split=state_dict["critic.4.weight"].shape[0] > 1, n_leaf=n_leaf, n_spine=n_spine)
    if "log_conc" in state_dict:
        from ppo_cleanrl import Agent as ConcAgent
        return ConcAgent(envs, n_leaf=n_leaf, n_spine=n_spine)
    return Agent(envs, n_leaf=n_leaf, n_spine=n_spine)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint's deterministic policy on a trace")
    parser.add_argument('--name', default='evaluate', help='Name of the evaluation (printed only)')
    parser.add_argument('--modelpath', required=True, help='Path to the trained model (.cleanrl_model)')
    parser.add_argument('--normpath', default=None,
                        help='Observation normalization file (.pkl); needed for every agent except ScoreAgent')
    parser.add_argument('--numepisodes', type=int, default=1, help='Number of episodes to run')
    parser.add_argument('--rewardtype', type=int, default=0,
                        help='Ignored, kept so that older command lines still parse: the reward is fixed in the '
                             'simulator (-unfinished flows/100)')
    parser.add_argument('--flowfile', default='traces/4x4/trace_4x4_load0.5_eval.txt',
                        help='Traffic trace to replay, relative to the scenario folder')
    parser.add_argument('--n-leaf', type=int, default=None, help='Number of leaves (default: read from the checkpoint)')
    parser.add_argument('--n-spine', type=int, default=None, help='Number of spines (default: read from the checkpoint)')
    parser.add_argument('--n-server', type=int, default=8, help='Servers per leaf; the trace must match')
    parser.add_argument('--write-flow-xml', action='store_true',
                        help='Also write the FlowMonitor XML and link-monitor files (about 30 MB per episode)')
    args = parser.parse_args()
    flow_path = os.path.abspath(args.flowfile)  # ns3gym runs the simulator from the ns-3 root

    state_dict = torch.load(args.modelpath, map_location=torch.device("cpu"))
    is_score = "score_lin.weight" in state_dict
    n_leaf, n_spine, per_dest = infer_topology(state_dict)
    n_leaf = args.n_leaf or n_leaf
    n_spine = args.n_spine or n_spine
    # the older Agent may predate the two critic-only observation extras: its input is then exactly (L+2) * action
    critic_extras = True
    if "actor_alpha.0.weight" in state_dict:
        n_obs, n_act = state_dict["actor_alpha.0.weight"].shape[1], state_dict["actor_alpha.4.weight"].shape[0]
        critic_extras = n_obs % n_act != 0
    print(f"Evaluation {args.name}: {n_leaf} leaves x {n_spine} spines, {args.n_server} servers per leaf, "
          f"per-destination actions: {per_dest}, critic extras in the observation: {critic_extras}")

    # Observation normalization with the statistics frozen at the end of training; ScoreAgent reads raw observations
    if is_score:
        obs_mean, obs_var = 0.0, 1.0 - 1e-8
    elif args.normpath and os.path.exists(args.normpath):
        with open(args.normpath, "rb") as f:
            norm = pickle.load(f)
        obs_mean, obs_var = norm["obs_mean"], norm["obs_var"]
        print("Loaded normalization stats.")
    else:
        raise SystemExit(f"This checkpoint needs its normalization file: --normpath {args.normpath!r} not found")
    normalize = lambda o: (o - obs_mean) / np.sqrt(obs_var + 1e-8)

    envs = gym.vector.AsyncVectorEnv([make_env(flow_path, per_dest, n_leaf, n_spine, args.n_server,
                                               args.write_flow_xml, critic_extras)])
    agent = build_agent(state_dict, envs, n_leaf, n_spine).to("cpu")
    print("Agent class:", type(agent).__name__)
    agent.load_state_dict(state_dict)
    agent.eval()

    inputs, outputs, episodic_returns = [], [], []
    for episode in range(args.numepisodes):
        obs, _ = envs.reset()
        obs = normalize(obs)
        print(obs)
        total_reward = 0.0
        for step_idx in range(NUM_STEPS):
            with torch.no_grad():
                inputs_tensor = torch.tensor(obs, dtype=torch.float32)
                actions = agent.act(inputs_tensor, deterministic=True)
                print("Starting STEP :", step_idx)
                next_obs, rewards, _, _, infos = envs.step(actions.cpu().numpy())
                next_obs = normalize(next_obs)
                if "final_info" in infos:
                    for info in infos["final_info"]:
                        if info is None or "episode" not in info:
                            continue
                        print(f"eval_episode={len(episodic_returns)}, episodic_return={info['episode']['r']}")
                        episodic_returns += [info["episode"]["r"]]
                inputs.append(obs)
                outputs.append(actions.cpu().numpy())
                obs = next_obs
                total_reward += rewards
        print("*****Average episodic reward:", total_reward)

    # observations seen and actions taken, as tensors (input/output pairs of the policy)
    inputs_tensor = torch.tensor(np.array(inputs), dtype=torch.float32).squeeze()
    outputs_tensor = torch.tensor(np.array(outputs), dtype=torch.float32).unsqueeze(1)
    print(inputs_tensor)
    print(outputs_tensor)
    envs.close()
