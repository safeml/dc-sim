# Trained models

The two PPO agents evaluated in deliverable D4.1. Both are `ScoreAgent` checkpoints (`ppo_cleanrl.py`): one split per
(source leaf, destination leaf), a linear score on the two queue depths of each path, one critic head per split.
They read raw observations, so there is no normalization file.

| File | Topology | Training | md5 |
|---|---|---|---|
| `ppo_2x2.cleanrl_model` | 2 leaves x 2 spines, 8 servers per leaf | 3.0M steps (937 iterations of 16 envs x 200 steps) | 77c1533d8d7d8e3994132bfe6fc77b18 |
| `ppo_4x4.cleanrl_model` | 4 leaves x 4 spines, 8 servers per leaf | 704k steps (220 iterations of 16 envs x 200 steps) | 85faff469236e9f5de40434e24e9aef9 |

Both were trained with the settings that are now the defaults of `ppo_cleanrl.py` (random traffic at load 0.4 to
0.6, 50 ms flowlets). With the current code, the equivalent commands are:

```bash
python3 ppo_cleanrl.py --n-leaf 2 --n-spine 2 --total-timesteps 3000000 --num-envs 16   # 2x2
python3 ppo_cleanrl.py --n-leaf 4 --n-spine 4 --total-timesteps 3000000 --num-envs 16   # 4x4, stopped after 220 iterations
```

## Evaluating

The leaf and spine counts and the per-destination mode are read from the checkpoint; the trace must be one for the
same topology (see `../traces`). From the scenario folder (`scratch/dc-sim`):

```bash
# one run, benchmark style (JSON line in out/results.jsonl); --perdest is required for these checkpoints
./run_one.sh out PPO 1 policy --policy=model --perdest --model=$PWD/models/ppo_2x2.cleanrl_model \
    --flowfile=$PWD/traces/2x2/trace_2x2_load0.5_eval.txt

# baselines on the same trace: the topology must be given explicitly (the default is 4x4)
./run_one.sh out Conga 1 Conga --enableFlowFile=true --flowFile=$PWD/traces/2x2/trace_2x2_load0.5_eval.txt \
    --leafCount=2 --spineCount=2
./run_one.sh out Uniform 1 policy --policy=uniform --perdest --n-leaf 2 --n-spine 2 \
    --flowfile=$PWD/traces/2x2/trace_2x2_load0.5_eval.txt
```
