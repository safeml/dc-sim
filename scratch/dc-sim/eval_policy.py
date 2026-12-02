"""One evaluation run of a policy on a trace: a trained checkpoint (--policy model) or a scripted baseline
(uniform, queue or CE softmin, ...), through the same ns3-gym interface as the PPO agent. Appends one JSON line
(mean FCT, flows, return) to --out; the simulator leaves its per-flow results_drl.log in the parent folder, so give
each run its own folder to run them in parallel. Raw (unnormalized) observations are used, except for old MLP
checkpoints, which need their norm file. Run it from a folder that also holds ppo_cleanrl.py (agent classes).

L leaves, S spines, one link per leaf-spine pair (4x4 by default; a checkpoint sets L and S itself):
Observation: CE[i][j][k] for src leaf i, dst leaf j != i, spine k -> L(L-1)S values (index (i*(L-1) + jj)*S + k)
             queues: for leaf i, spine j: [leaf uplink, spine downlink] -> 2LS values at L(L-1)S + (i*S + j)*2
             last action, then 2 critic-only extras
Action: LS values, per source leaf a vector over the spines (normalized in ExecuteActions), or L(L-1)S with
--perdest, one per (source, destination).
"""
import argparse, json, os, sys, time
import numpy as np
from ns3gym import ns3env

p = argparse.ArgumentParser()
p.add_argument("--policy", required=True)
p.add_argument("--run", type=int, default=0)
p.add_argument("--flowfile", required=True)
p.add_argument("--out", required=True)
p.add_argument("--saveobs", default="")
p.add_argument("--beta", type=float, default=0.1)     # queue policy strength
p.add_argument("--S", type=float, default=30.0)       # Dirichlet total concentration around uniform
p.add_argument("--queueavg", action="store_true")     # simulator averages queues over each step
p.add_argument("--label", default="")
p.add_argument("--perdest", action="store_true")  # simulator takes one split per (source, destination): action L(L-1)S
p.add_argument("--model", default="")
p.add_argument("--norm", default="")
p.add_argument("--sample", action="store_true")   # sample from the Dirichlet instead of using its mean
p.add_argument("--n-leaf", type=int, default=4)    # ignored with --policy model: read from the checkpoint
p.add_argument("--n-spine", type=int, default=4)
p.add_argument("--n-server", type=int, default=8)  # servers per leaf; the trace must match
p.add_argument("--flowlet", default="")  # CONGA flowlet timeout in microseconds (simulator default: 50000, 50 ms)
a = p.parse_args()
L, S = a.n_leaf, a.n_spine
rng = np.random.default_rng(1000 + a.run)
agent = None
if a.policy == "model":
    import pickle, types, torch
    from ppo_cleanrl import Agent, ScoreAgent
    torch.manual_seed(1000 + a.run)
    sd = torch.load(a.model, map_location="cpu")
    space = lambda n: types.SimpleNamespace(shape=(n,))
    if "score_lin.weight" in sd:          # raw observations; per destination when the src/dst index lists differ
        L, S = int(sd["src_idx"].max()) + 1, sd["id_feat"].shape[1]
        nd_ = not torch.equal(sd["src_idx"], sd["dst_idx"])
        act = L * (L - 1) * S if nd_ else L * S
        agent = ScoreAgent(types.SimpleNamespace(single_observation_space=space(L * (L - 1) * S + 2 * L * S + act + 2),
                                                 single_action_space=space(act)),
                           use_ids=sd["score_lin.weight"].shape[1] > 2, hidden=16 if "score_mlp.0.weight" in sd else 0,
                           per_split=sd["critic.4.weight"].shape[0] > 1, n_leaf=L, n_spine=S)
        n_mean, n_var = 0.0, 1.0 - 1e-8
        assert nd_ == a.perdest, "pass --perdest for a per-destination checkpoint (and only then)"
    else:                                  # MLP Agent: one concentration per leaf, L*S logits
        L = sd["log_conc"].shape[0]; S = sd["actor_logits.4.weight"].shape[0] // L
        agent = Agent(types.SimpleNamespace(single_observation_space=space(L * (L - 1) * S + 3 * L * S + 2)),
                      n_leaf=L, n_spine=S)
        with open(a.norm, "rb") as f:
            nd = pickle.load(f)
        n_mean, n_var = np.asarray(nd["obs_mean"]), np.asarray(nd["obs_var"])
    agent.load_state_dict(sd)
    agent.eval()


def ce_cost(obs):
    ce = obs[:L * (L - 1) * S].reshape(L, L - 1, S)       # [src, dst-index, spine]
    return ce.mean(axis=1)                    # [src, spine]


def q_cost(obs):
    q0 = L * (L - 1) * S
    q = obs[q0:q0 + 2 * L * S].reshape(L, S, 2)   # [leaf, spine, (uplink, downlink)]
    up = q[:, :, 0]
    down = q[:, :, 1]                          # spine j -> leaf i
    cost = np.zeros((L, S))
    for i in range(L):
        for j in range(S):
            cost[i, j] = up[i, j] + np.mean([down[d, j] for d in range(L) if d != i])
    return cost


def q_cost_dest(obs):
    """cost[i, jj, k] = uplink queue leaf i -> spine k + downlink queue spine k -> destination leaf."""
    q0 = L * (L - 1) * S
    q = obs[q0:q0 + 2 * L * S].reshape(L, S, 2)
    cost = np.zeros((L, L - 1, S))
    for i in range(L):
        dests = [d for d in range(L) if d != i]
        for jj, d in enumerate(dests):
            cost[i, jj] = q[i, :, 0] + q[d, :, 1]
    return cost


def softmin(cost, beta):
    z = -beta * (cost - cost.min(axis=1, keepdims=True))
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def static_b21():
    assert (L, S) == (4, 4), "b21 is a 4x4 split"
    m = np.zeros((L, S))
    for i in range(L):
        s0 = 1.0 / 7.0 if i == 0 else 0.21
        m[i] = [s0] + [(1 - s0) / 3] * 3
    return m


def policy(obs):
    if a.policy == "uniform":
        m = np.full((L, S), 1.0 / S)
    elif a.policy == "b21":
        m = static_b21()
    elif a.policy == "ce_b0.5":
        m = softmin(ce_cost(obs), 0.5)
    elif a.policy == "ce_b2":
        m = softmin(ce_cost(obs), 2.0)
    elif a.policy == "qdest":
        c = q_cost_dest(obs).reshape(L * (L - 1), S)
        m = softmin(c, a.beta)
    elif a.policy == "queue":
        m = softmin(q_cost(obs), a.beta)
    elif a.policy == "dirS":
        m = rng.dirichlet(np.full(S, a.S / S), size=L)
    elif a.policy == "dirnoise":
        m = rng.dirichlet(np.full(S, np.log(2.0) + 1.0), size=L)  # softplus(0)+1 = 1.693
    elif a.policy == "model":
        x = (obs - n_mean) / np.sqrt(n_var + 1e-8)
        with torch.no_grad():
            m = agent.act(torch.tensor(x, dtype=torch.float32).unsqueeze(0), deterministic=not a.sample).numpy()
    else:
        sys.exit("unknown policy")
    m = np.asarray(m).reshape(-1, S)
    if a.perdest and m.shape[0] == L:
        # per-leaf policy in per-destination mode: the same split for each destination of a source leaf
        # (row order i*(L-1)+jj); without this the simulator reads L(L-1)S values from an LS-value action
        m = np.repeat(m, L - 1, axis=0)
    expected = L * (L - 1) if a.perdest else L
    assert m.shape[0] == expected, f"policy gave {m.shape[0]} splits, simulator expects {expected}"
    return m.reshape(-1).astype(np.float32)


sim_args = {"--enableFlowFile": "true", "--flowFile": a.flowfile,
            "--leafCount": L, "--spineCount": S, "--serverCount": a.n_server}
if a.perdest:
    sim_args["--perDestAction"] = "true"
if a.queueavg:
    sim_args["--queueObsAvg"] = "true"
if a.flowlet:
    sim_args["--congaFlowletTimeout"] = a.flowlet
env = ns3env.Ns3Env(stepTime=0.3, simArgs=sim_args)
r = env.reset()
obs = np.asarray(r[0] if isinstance(r, tuple) else r, dtype=np.float64)
obs_log, ret, steps, done = [], 0.0, 0, False
while not done and steps < 260:   # safety cap: trace replay ends at END_TIME (200 steps)
    obs_log.append(obs.copy())
    res = env.step(policy(obs))
    if len(res) == 5:
        o, rew, term, trunc, _ = res
        done = term or trunc
    else:
        o, rew, done, _ = res
    obs = np.asarray(o, dtype=np.float64)
    ret += float(rew)
    steps += 1

# results_drl.log is written by the simulator in its working directory (parent of this one) after Simulator::Run
res_file = os.path.join(os.path.dirname(os.getcwd()), "results_drl.log")
wt, n = None, None
for _ in range(300):
    try:
        with open(res_file) as f:
            lines = f.read().splitlines()
        if lines and lines[-1].startswith("#wb="):
            wt = float(lines[-1].split("wt=")[1].split()[0].rstrip(","))
            n = sum(1 for x in lines if x and not x.startswith("#"))
            break
    except FileNotFoundError:
        pass
    time.sleep(1)
try:
    env.close()
except Exception:
    pass
if a.saveobs:
    np.save(a.saveobs, np.array(obs_log))
with open(a.out, "a") as f:
    f.write(json.dumps({"policy": a.label or a.policy, "obsdim": len(obs), "run": a.run, "fct": wt, "nflows": n, "ret": ret, "steps": steps}) + "\n")
print("DONE", a.policy, a.run, wt, n, ret, steps)
