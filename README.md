# dc-sim: load balancing in a leaf-spine datacenter with ns-3 and deep reinforcement learning

## What this is

An ns-3 simulation of a leaf-spine datacenter, used in the [ANR SAFE project](https://safeml.github.io/) to compare load-balancing schemes on TCP flow completion time (FCT):

- **ECMP**: per-flow hashing.
- **CONGA**: congestion-aware flowlet routing (`Conga`).
- **DRL**: a PPO agent, connected through ns3-gym, replaces CONGA's uplink choice. Every 0.3 s of simulated time it sets, for each (source leaf, destination leaf) pair, the probability of sending a new flowlet to each spine. CONGA's flowlet table still applies: the probabilities are only used when a flowlet expires and a new port must be picked.

Default topology: 4 leaves, 4 spines, 8 servers per leaf, one link per leaf-spine pair (denoted 4x4 scenario). Server links are 5 Mbps and leaf-spine links 10 Mbps. The link between leaf 0 and spine 0 runs at half capacity (`--firstLinkAsymetric=true`, `--asymReduction=2`), which is what makes load balancing non-trivial.

**Load.** The load of a trace or of a training episode is the traffic each leaf offers, as a fraction of its uplink capacity with all leaf-spine links at full rate. Each server starts flows at rate load × server rate / oversubscription, where oversubscription = servers × server rate / (spines × links × spine rate): 1 for 4x4, 2 for 2x2. The half-capacity link is not taken into account, so the links of leaf 0 are loaded more than the nominal value:

| Nominal load | Leaf 0, 4x4 (35 of 40 Mbps) | Leaf 0, 2x2 (15 of 20 Mbps) |
|---|---|---|
| 0.5 | 0.57 | 0.67 |
| 0.7 | 0.80 | 0.93 |

## Contents

| Path | What it is |
|---|---|
| `dc-sim.cc` | The simulation: topology, routing, traffic, flow results |
| `mygym.h`, `mygym.cc` | The ns3-gym interface (observation, action, reward) |
| `ppo_cleanrl.py` | PPO training; also defines the agent classes used by the evaluators |
| `eval_policy.py`, `run_one.sh` | Benchmark: one run per process, runs in parallel |
| `generate_ppo_traces.py` | Sequential evaluation of a checkpoint |
| `gen_trace.py` | Writes traffic traces with the training traffic generator |
| `models/` | Already trained 2x2 and 4x4 agents ([models/README.md](scratch/dc-sim/models/README.md)) |
| `traces/` | The traces used for the evaluation ([traces/README.md](scratch/dc-sim/traces/README.md)) |

## Setup

The repository is a complete ns-3.39 tree that already contains the CONGA module (`src/conga-routing`). The ns3-gym (the `opengym` module) has to be added. Tested on Ubuntu 22.04 and 24.04.

### 1. System packages

```bash
sudo apt install g++ cmake ninja-build git pkg-config libzmq5 libzmq3-dev libprotobuf-dev protobuf-compiler
```

The Python side needs Python 3.10 or 3.11 (ns3gym needs numpy 1.23, which has no packages for Python 3.12):

- Ubuntu 22.04 (Python 3.10): `sudo apt install python3-venv`
- Ubuntu 24.04 (Python 3.12): install 3.11 alongside it

  ```bash
  sudo add-apt-repository ppa:deadsnakes/ppa
  sudo apt install python3.11 python3.11-venv
  ```

### 2. ns-3 with ns3-gym

Clone this repository, then from its root:

```bash
git clone https://github.com/safeml/ns3-gym.git contrib/opengym
git -C contrib/opengym checkout sdwan
./ns3 configure
./ns3 build
```

`./ns3 configure` must list `opengym` and `conga-routing` among the modules to be built; it also generates the protobuf messages that the ns3gym Python package needs. After changing the scenario, `./ns3 build scratch/dc-sim/dc-sim` rebuilds only it.

### 3. Python environment

From the root of the clone:

```bash
python3.11 -m venv ~/dcsim-venv        # python3 on Ubuntu 22.04
source ~/dcsim-venv/bin/activate
pip install ./contrib/opengym/model/ns3gym
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install tyro "tensorboard<2.20" "protobuf==3.20.3" "numpy==1.23.5"
```

Activate the venv in every new shell before running the Python scripts or `run_one.sh`. The versions are pinned because of ns3gym: its code uses `np.float` and `np.int`, which numpy 1.24 removed, and its generated protobuf code needs protobuf 3.20 (tensorboard 2.20 and later need protobuf 6 or later). The CPU build of torch is enough: the models are small and the simulator is the bottleneck.

### 4. Check

```bash
./ns3 run "dc-sim --runMode=Conga --leafCount=2 --spineCount=2 --randomSeed=1 --simSeed=1 --enableFlowFile=true --flowFile=$PWD/scratch/dc-sim/traces/2x2/trace_2x2_load0.5_eval.txt"
tail -n 1 results_conga.log      # ... wt=1.32839 ... (mean FCT in seconds)
```

## Running the baselines

Baselines need no Python. Run them from the ns-3 root:

```bash
# Random traffic
./ns3 run "dc-sim --runMode=ECMP"
./ns3 run "dc-sim --runMode=Conga --randomSeed=1"

# Replay a traffic trace
./ns3 run "dc-sim --runMode=Conga --enableFlowFile=true --flowFile=$PWD/scratch/dc-sim/traces/4x4/trace_4x4_load0.5_eval.txt"

# Another topology (the trace, if any, must be generated for it)
./ns3 run "dc-sim --runMode=ECMP --leafCount=2 --spineCount=2 --serverCount=8 --linkCount=1"
```

`--runMode` defaults to `DRL`, which blocks until a gym agent connects, so always set it for a baseline.

Main simulator flags (defaults in parentheses):

| Flag | Meaning |
|---|---|
| `--runMode` (`DRL`) | `Conga`, `ECMP` or `DRL` |
| `--leafCount` (4), `--spineCount` (4), `--serverCount` (8), `--linkCount` (1) | Leaves, spines, servers per leaf, links per leaf-spine pair |
| `--spineLeafCapacity` (10), `--leafServerCapacity` (5) | Link capacities in Mbps |
| `--firstLinkAsymetric` (true), `--asymReduction` (2) | Divide the capacity of the leaf 0 to spine 0 link by this factor |
| `--transportProt` (`Tcp`) | `Tcp` or `DcTcp` |
| `--EndTime` (60), `--FlowLaunchEndTime` (35) | End of the simulation and of flow arrivals, in seconds |
| `--congaFlowletTimeout` (50000) | Flowlet timeout in microseconds (50 ms). A value longer than the run gives one path per flow. |
| `--enableFlowFile` (false), `--flowFile` | Replay a trace instead of generating random traffic |
| `--minLoad` (0.4), `--maxLoad` (0.6) | Random traffic only: the load is drawn uniformly in this range for each run. `--load` is overwritten by this draw; set both bounds to the same value to fix the load |
| `--randomSeed` (0), `--simSeed` (0) | With `--randomSeed=0` the run number comes from the clock, so runs are not reproducible |
| `--writeFlowXml` (false) | Also write the FlowMonitor XML and link-monitor files |
| `--perDestAction` (false) | DRL: one split per (source leaf, destination leaf) pair instead of one per source leaf; set by the Python scripts |
| `--criticExtras` (true) | DRL: append two values to the observation, the generated load and the number of unfinished flows divided by 100. Only the critic (value function) reads them, to predict the return better; the policy does not see them, so it does not depend on information a switch would not have |

`./ns3 run "dc-sim --PrintHelp"` lists all of them.

### Outputs

The simulator writes `results_<mode>.log` and `flow_evolution_<mode>.log` in its working directory (the ns-3 root with `./ns3 run`), where `<mode>` is the run mode in lower case (`results_conga.log`, `results_drl.log`, ...). Each run overwrites them. A relative `--flowFile` is resolved against the same directory.

`results_<mode>.log` has one line per flow, with the columns

```
# src dst rx tx b t fs b.fs lr dpr
```

source and destination address, bytes received and sent, throughput in Kbps, duration in seconds (the FCT), bytes received by the sink, throughput times size, lost-packet rate, and (sent - received) / sent packets. The last line is a summary:

```
#wb=<size-weighted mean throughput>, wt=<mean FCT in s> , fs=<mean flow size>, lr=..., dpr=...
```

`wt` is the figure used to compare schemes.

## Training

Run from `scratch/dc-sim` inside the ns-3 tree: `ns3gym` looks upward from the working folder for the `ns3` runner and starts each simulator from the ns-3 root. Each parallel environment starts its own simulator process. The defaults are the configuration of the final models:

```bash
python3 ppo_cleanrl.py --total-timesteps 3000000 --num-envs 16
```

The main defaults, each of which can be changed on the command line (`python3 ppo_cleanrl.py --help`):

- `--per-dest-action` (on): one split per (source leaf, destination leaf) pair instead of one per source leaf.
- `--per-pair-reward` (on): each split is rewarded by the unfinished flows of its own leaf pair, with its own value output. This is what made the agent learn; with a single global reward (`--no-per-pair-reward`) it stalls close to uniform splitting. It requires `--per-dest-action` and `--agent score`.
- `--score-hidden 0`: a linear policy with two weights, on the leaf uplink queue and on the spine downlink queue of each path. The policy is a Dirichlet distribution per split, with total concentration `--init-concentration` (5).
- `--update-epochs 3`, `--gae-lambda 0.98`, `--actor-lr-scale 5` (actor learning rate 5 times the critic's).
- `--eval-episodes 0`: no extra evaluation episodes after training; use the evaluation scripts below.

Other topologies: add `--n-leaf`, `--n-spine` and `--n-server` (defaults 4, 4, 8), e.g. `--n-leaf 2 --n-spine 2` for the 2x2 model. They are passed to the simulator, and the script checks at startup that the observation and action sizes match.

Training uses random traffic: each episode draws a load in `[minLoad, maxLoad]`. An episode lasts at most 200 steps of 0.3 s (60 s) and ends earlier once all flows are served. The reward is minus the number of unfinished flows, divided by 100.

Checkpoints and TensorBoard logs go to `RUNS_DIR`, set at the top of `ppo_cleanrl.py` (`~/conga-drl/kan/runs`), in a folder named `<env>__<exp>__<seed>__<yy-mm-dd-HH_MM_SS>__<L>x<S>_p<pid>`. A checkpoint `ppo_cleanrl_iter_<n>.cleanrl_model` is saved every `--save-frequency` iterations (20), together with `ppo_cleanrl_latest.cleanrl_model`. One iteration is `num_envs` x 200 steps.

```bash
tensorboard --logdir ~/conga-drl/kan/runs

# Resume: repeat the original flags and add
python3 ppo_cleanrl.py <same flags> --load-model <path>.cleanrl_model --start-iteration <n>
```

Metrics worth watching:

- `charts/episodic_return`: the global return (higher is better). It is noisy because the load changes from episode to episode.
- `policy/queue_weight_up`, `policy/queue_weight_down`: the two queue weights. They should become negative (avoid long queues) and keep growing in magnitude.
- `policy/queue_slope`: slope of the spine share against the queue cost; negative when the policy reacts to queues.
- `policy/slow_link_contrast`: how much less traffic spine 0 gets on pairs that involve leaf 0 than elsewhere; it should become negative.
- `losses/approx_kl`, `losses/update_epochs_done`, `losses/explained_variance`: usual PPO health checks.

## Evaluation

Evaluation replays a fixed traffic trace with each scheme and compares the mean FCT. The reference results use the default 50 ms flowlet timeout for all schemes.

### Traces

The evaluation traces are in `traces/2x2` and `traces/4x4` ([traces/README.md](scratch/dc-sim/traces/README.md)): `trace_<L>x<S>_load0.5_eval.txt` is the main trace of each topology, the others are held-out traces. To generate another one with the same generator as the training traffic:

```bash
python3 gen_trace.py <load> <seed> <out>                 # 4x4, e.g. gen_trace.py 0.5 1051 trace.txt
python3 gen_trace.py 0.5 2032 trace_3x2.txt --leaves 3 --spines 2 --servers 8
```

The format is `src dst start port size` per flow, with global server indices and a `-` line between leaves. The file must have LF line endings (`gen_trace.py` writes them, and `.gitattributes` keeps the committed traces in LF); the simulator's parser rejects CRLF.

The topology is never read from the trace. Pass it with the simulator flags (`--leafCount`, `--spineCount`) or the `eval_policy.py` flags (`--n-leaf`, `--n-spine`); only a checkpoint brings its own. Nothing checks that trace and topology agree: a 2x2 trace on the default 4x4 topology runs without error, with leaves 2 and 3 idle.

### Parallel benchmark: `run_one.sh`

`run_one.sh <out dir> <label> <run> <mode> [args...]` does one run in its own folder `<out dir>/run_<label>_<run>`, so that runs can go in parallel and each keeps its per-flow log.

- Mode `Conga` or `ECMP`: the simulator alone, with `--randomSeed=<run> --simSeed=<run>`. The arguments are simulator flags.
- Mode `policy`: `eval_policy.py` through ns3-gym. The arguments are `eval_policy.py` flags.

Activate the Python environment that has `ns3gym` before running (`source <venv>/bin/activate`), or set `PY=<venv>/bin/python`. Environment variables: `NS3_ROOT` (ns-3 tree, default: the tree that holds `run_one.sh`), `PROG` (program name, default `dc-sim`), `PY` (Python with `ns3gym`, default the `python3` of the active venv), `SRC` (folder holding `eval_policy.py` and `ppo_cleanrl.py`, default `$NS3_ROOT/scratch/$PROG`) and `TMO` (timeout per run in seconds, default 3600). The script calls the built binary directly, so build first. Use absolute paths without spaces for the trace and the checkpoint.

```bash
chmod +x run_one.sh   # once, if the checkout did not keep the executable bit
# 2x2: the checkpoint brings its topology, the other schemes need it explicitly
T=$PWD/traces/2x2/trace_2x2_load0.5_eval.txt; M=$PWD/models/ppo_2x2.cleanrl_model
TOPO="--leafCount=2 --spineCount=2"
for i in $(seq 1 16); do
  echo "out DRL $i policy --policy=model --perdest --model=$M --flowfile=$T"
  echo "out Uniform $i policy --policy=uniform --perdest --n-leaf 2 --n-spine 2 --flowfile=$T"
  echo "out Conga $i Conga $TOPO --enableFlowFile=true --flowFile=$T"
done | xargs -P 8 -L 1 ./run_one.sh
echo "out ECMP 1 ECMP $TOPO --enableFlowFile=true --flowFile=$T" | xargs -L 1 ./run_one.sh
```

A line must not end with a space: `xargs -L 1` then joins it with the next line, and both runs fail or never start. This happens when a line ends with an empty variable, which is why `$TOPO` comes before the trace (it is empty for the default 4x4).

The flowlet timeout defaults to 50 ms. For one path per flow, set it to 50 s: `--congaFlowletTimeout=50000000` on the CONGA and ECMP lines, `--flowlet=50000000` on the `policy` lines (`eval_policy.py` passes it to the simulator).

ECMP is deterministic for a given trace, so one run is enough. The other schemes vary from run to run; use at least 16 runs each.

Reading the results:

- Every run, policy or baseline, appends one JSON line to `<out dir>/results.jsonl`: `policy` (the label), `run`, `fct` (mean FCT in seconds) and `nflows` (number of flows); policy runs also give `ret`, the episode return. A `null` `fct` means the run failed: see `status.log` and `eval.log` (policy) or `sim.log` (baselines) in its folder.
- `results.jsonl` is never cleared, so lines from earlier runs stay in it. To start from scratch, delete it (or the whole out dir) or use a new out dir; a run that reuses a run folder overwrites that folder's logs but adds a new JSON line.
- Mean FCT per scheme:

```bash
python3 -c "import json,collections,statistics as s; d=collections.defaultdict(list)
for l in open('out/results.jsonl'):
    r=json.loads(l); r['fct'] is not None and d[r['policy']].append(r['fct'])
for k,v in d.items(): print(k, len(v), round(s.mean(v),3))"
```

- The per-flow results of each run are in its folder, in `results_<mode>.log` (`results_drl.log` for policy runs); the `fct` in the JSON line is the `wt` on its last line.

### `eval_policy.py`

One process runs one episode and appends one JSON line to `--out`. Main flags:

- `--policy`: `model` (a checkpoint, given with `--model`; it uses the mean of the policy unless `--sample` is set), or a scripted policy: `uniform`, `queue` (softmin of queue lengths, per source leaf, strength `--beta`), `qdest` (the same per destination, needs `--perdest`), and a few others listed in the file.
- `--perdest`: one split per (source, destination) leaf pair. For a checkpoint it must match the training: set it exactly when the model was trained with `--per-dest-action` (the script checks). Scripted per-leaf policies such as `uniform` can be run either way; with `--perdest` their split is repeated for each destination.
- `--flowfile`, `--out`: required. `--run` and `--label` identify the run in the JSON line.
- `--n-leaf`, `--n-spine`, `--n-server`: topology for scripted policies. With a checkpoint, leaves and spines are read from it.
- `--flowlet`: CONGA flowlet timeout in microseconds, passed to the simulator as `--congaFlowletTimeout` (default: the simulator's 50 ms).

It must run from a folder that also holds `ppo_cleanrl.py`, and it looks for `results_drl.log` in the parent of that folder. `run_one.sh` sets this up, so prefer it to calling the script directly.

### Sequential alternative: `generate_ppo_traces.py`

Runs the episodes one after the other in a single process, from `scratch/dc-sim`:

```bash
python3 generate_ppo_traces.py --name <label> --modelpath models/ppo_4x4.cleanrl_model --numepisodes 1 \
    [--flowfile <trace>] [--write-flow-xml] [--normpath <norm>.pkl]
```

The topology and the per-destination mode are read from the checkpoint. `--flowfile` defaults to `traces/4x4/trace_4x4_load0.5_eval.txt`; `--normpath` is only needed for MLP agents (`--agent mlp`). The simulator runs from the ns-3 root and overwrites `results_drl.log` there at each episode. `--write-flow-xml` also writes the FlowMonitor XML and link-monitor files.

## CONGA helper additions

The DRL mode relies on functions added to `Ipv4CongaRoutingHelper` in the modified CONGA module (`src/conga-routing/helper/ipv4-conga-routing-helper.h` in the ns-3 tree):

- `getLeafCongestionTable`, `getAllCongestionTables`: read the congestion (CE) seen by each leaf, per destination leaf and uplink port.
- `setPortProbability`: set the probability that a new flowlet is assigned to each port.
- `setOverrideMode`, `isOverrideMode`: switch from CONGA's own port choice to these probabilities.

Ports are leaf interface numbers. Interface 0 is the loopback and the servers take 1 to `serverCount`, so the uplink to spine `s` on link `l` is port `serverCount + 1 + s*linkCount + l`: 9 to 12 with the defaults (`MyGymEnv::UplinkPort`).

```cpp
auto table = congaRoutingHelper.getAllCongestionTables();

// print the congestion table of every leaf: table[source leaf][destination leaf][port]
for (auto srcLeaf : table) {
  NS_LOG_INFO("###### Leaf src : " << srcLeaf.first);
  for (auto dstLeaf : srcLeaf.second) {
    NS_LOG_INFO("  -- dst : " << dstLeaf.first);
    for (auto port : dstLeaf.second) {
      CongestionInfo congestion = port.second;
      NS_LOG_INFO("    port " << port.first << ", ce:" << congestion.CE);
    }
  }
}

// congestion from leaf 0 to leaf 1 through port 9 (spine 0)
NS_LOG_INFO("Congestion leaf 0 -> 1 for port 9 : " << table[0][1][9].CE);
```

`setPortProbability(srcLeaf, dstLeaf, ports)` only has an effect in override mode:

```cpp
congaRoutingHelper.setOverrideMode(true); // necessary

PortChance p9 = {9, 0.8};   // 80% of new flowlets through port 9 (spine 0)
PortChance p10 = {10, 0.2}; // 20% through port 10 (spine 1)

// for traffic from leaf 1 to leaf 0, and from leaf 0 to leaf 1
congaRoutingHelper.setPortProbability(1, 0, std::vector<PortChance>({p9, p10}));
congaRoutingHelper.setPortProbability(0, 1, std::vector<PortChance>({p9, p10}));
```

In override mode the routing no longer uses CONGA's congestion-based choice: a new flowlet follows the port probabilities when they are set for its leaf pair, and ECMP otherwise. Packets of an ongoing flowlet keep their port. In DRL mode `dc-sim.cc` turns override mode on and starts with uniform probabilities for every leaf pair; `MyGymEnv::ExecuteActions` then updates them at every step.

## Example: the 4x4 scenario

The default topology (4 leaves, 4 spines, 8 servers per leaf, leaf 0 to spine 0 at half capacity), trained and evaluated as above.

### Training

```bash
cd scratch/dc-sim
python3 ppo_cleanrl.py --total-timesteps 3000000 --num-envs 16
```

The policy learns only two numbers, the queue weights `w_up` and `w_down`, shared by all 12 leaf pairs and all spines. The score of spine `k` for traffic from leaf `i` to leaf `d` is `w_up * uplink_queue(i, k) / 50 + w_down * downlink_queue(k, d) / 50` (queues in packets), and the mean split over the spines is a softmax of these scores (mixed with 4% uniform). The program reports 15 actor parameters: the two weights, a bias that has no effect (it adds the same value to every spine's score), and 12 concentrations, one per leaf pair, fixed at 5. The critic, used only during training, has about 13,000 parameters. Each iteration is 16 episodes of 200 steps (3,200 steps). Performance stops improving at about iteration 120, well before the 3,000,000 steps, so the run can be stopped there. `models/ppo_4x4.cleanrl_model` is iteration 220 of this run.

What the run looks like in TensorBoard:

| Iteration | `queue_weight_up` / `queue_weight_down` | Meaning |
|---|---|---|
| 0 | 0 / 0 | Uniform splits |
| 20 | about -0.1 | Starts avoiding queued paths |
| 60 | about -0.4 | |
| 100 | about -1.0 | |
| 120 to 220 | about -1.5 to -2.0 | Weights keep growing, FCT no longer improves |

`policy/slow_link_contrast` becomes negative (about -0.06 at iteration 80): spine 0 gets less traffic on the leaf pairs that use the slow link.

### Evaluation

The trace `traces/4x4/trace_4x4_load0.5_eval.txt` has 1180 flows (load about 0.5) over 35 s. All schemes use 50 ms flowlets; the "uniform" reference sends the same split to every spine.

```bash
T=$PWD/traces/4x4/trace_4x4_load0.5_eval.txt
M=$PWD/models/ppo_4x4.cleanrl_model
for i in $(seq 1 16); do
  echo "out DRL $i policy --policy=model --perdest --model=$M --flowfile=$T"
  echo "out Uniform $i policy --policy=uniform --perdest --flowfile=$T"
  echo "out Conga $i Conga --enableFlowFile=true --flowFile=$T"
done | xargs -P 8 -L 1 ./run_one.sh
echo "out ECMP 1 ECMP --enableFlowFile=true --flowFile=$T" | xargs -L 1 ./run_one.sh
```

### Results

Mean FCT over the checkpoints of one training run (16 runs each, in seconds):

| Scheme | Mean FCT (s) |
|---|---|
| ECMP | 3.539 |
| Uniform splits | 3.18 |
| DRL, iteration 20 | 3.039 |
| DRL, iteration 40 | 2.983 |
| DRL, iteration 60 | 2.888 |
| DRL, iteration 100 | 2.845 |
| DRL, iteration 120 | 2.787 |
| DRL, iteration 220 | 2.793 |
| CONGA | 2.708 |

500 runs each of the final checkpoint (iteration 220) and CONGA. ECMP gives the same result in every run on a given trace:

| | DRL | CONGA | ECMP |
|---|---|---|---|
| Mean FCT, s (95% CI) | 2.792 (2.787 to 2.797) | 2.713 (2.707 to 2.718) | 3.539 |
| Per-flow FCT P50 / P99, s | 2.07 / 14.7 | 2.03 / 14.0 | 2.36 / 24.6 |
| Flows using the slow link, mean FCT, s | 2.66 | 2.56 | 4.07 |
| Mean per-flow throughput, Kbps | 1109 | 1158 | 984 |

DRL is 21% faster than ECMP and 2.9% slower than CONGA, covering about 90% of CONGA's gain over ECMP. With 50 s flowlets (one path per flow), the same model matches CONGA: 2.853 s against 2.865 s.

On the held-out traces (500 runs each, 50 ms flowlets, mean FCT in seconds):

| Trace | DRL | CONGA | ECMP | DRL vs CONGA |
|---|---|---|---|---|
| `trace_4x4_load0.3_seed1030` | 1.803 | 1.786 | 1.959 | +1.0% |
| `trace_4x4_load0.5_seed1052` | 2.810 | 2.691 | 3.431 | +4.4% |
| `trace_4x4_load0.7_seed1070` | 5.571 | 4.979 | 5.865 | +11.9% |

The gap to CONGA grows with load; 0.7 is outside the training range (0.4 to 0.6). DRL beats ECMP on every trace, and uniform splits by 0.35 s at load 0.5 and 0.63 s at 0.7.

These results come from a policy with two weights, updated every 0.3 s from a central controller, while CONGA decides per flowlet in the switches with in-band congestion feedback.

## Example: the 2x2 scenario

`models/ppo_2x2.cleanrl_model`, trained with `--n-leaf 2 --n-spine 2` (937 iterations), evaluated on the `traces/2x2` traces, 500 runs each (mean FCT in seconds):

| Trace | Flowlets | DRL | CONGA | ECMP | DRL vs CONGA |
|---|---|---|---|---|---|
| `trace_2x2_load0.5_eval` | 50 ms | 1.373 | 1.272 | 3.381 | +8.0% |
| `trace_2x2_load0.5_eval` | 50 s | 1.495 | 1.442 | 3.381 | +3.7% |
| `trace_2x2_load0.5_seed2251` | 50 ms | 1.421 | 1.354 | 2.957 | +4.9% |
| `trace_2x2_load0.5_seed2251` | 50 s | 1.564 | 1.519 | 2.957 | +3.0% |
| `trace_2x2_load0.7_seed2271` | 50 ms | 5.836 | 5.936 | 7.708 | -1.7% |
| `trace_2x2_load0.7_seed2271` | 50 s | 5.517 | 6.200 | 7.708 | -11.0% |

DRL halves ECMP's FCT and beats CONGA at load 0.7. In the last row, 113 of the 500 CONGA runs still had unfinished flows at 60 s; they are counted at 60 s, so CONGA's value is a lower bound. Uniform splits on the main trace give 1.691 s.

## Known limitations

- The Python agents assume one link per leaf-spine pair. The simulator accepts `--linkCount` for the baselines, but training fails its size check with more than one link, and DRL mode aborts with `--linkCount=2` and `--firstLinkAsymetric=true`.
- A trace must be generated for the same number of leaves and servers per leaf as the simulated topology; nothing checks it.
- The slow link is always leaf 0 to spine 0; `policy/slow_link_contrast` relies on it.
- The step time (0.3 s, not a command-line flag), `--EndTime` (60 s) and `num_steps` (200) in the Python scripts must be changed together.
- `--seed` does not make training reproducible, because the simulator takes its run number from the clock.
- The code runs on Linux only (`ppo_cleanrl.py` uses `os.sched_setaffinity`). Scripts and traces copied through Windows may get CRLF line endings; convert them back (`sed -i 's/\r$//' <file>`) before use.

## License

ns-3, ns3-gym and this scenario are distributed under the GNU General Public License v2; see `LICENSE` at the repository root.

The CONGA module (`src/conga-routing`) is ported to ns-3.39 from [ns3-load-balance](https://github.com/snowzjx/ns3-load-balance) (GPL v2), with bug fixes. CONGA itself is described in M. Alizadeh et al., "CONGA: Distributed congestion-aware load balancing for datacenters", ACM SIGCOMM 2014.
