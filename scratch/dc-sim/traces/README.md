# Evaluation traces

The traffic traces used for the benchmarks. Each is one sample of the training traffic
generator (Poisson flow arrivals per server until 35 s, exponential sizes with mean 300 KB, destination uniform
among the servers of the other leaves); the agents never saw them during training.

| File | Topology | Load | Flows |
|---|---|---|---|
| `2x2/trace_2x2_load0.5_eval.txt` | 2x2 | 0.5 | 294 |
| `2x2/trace_2x2_load0.5_seed2251.txt` | 2x2 | 0.5 | 272 |
| `2x2/trace_2x2_load0.7_seed2271.txt` | 2x2 | 0.7 | 409 |
| `4x4/trace_4x4_load0.5_eval.txt` | 4x4 | 0.5 | 1180 |
| `4x4/trace_4x4_load0.3_seed1030.txt` | 4x4 | 0.3 | 698 |
| `4x4/trace_4x4_load0.5_seed1052.txt` | 4x4 | 0.5 | 1130 |
| `4x4/trace_4x4_load0.7_seed1070.txt` | 4x4 | 0.7 | 1631 |

The load is the nominal value, computed with all links at full capacity; leaf 0 is loaded more (see "Load" in the main README).

The `_eval` traces are the original evaluation traces. The others are held-out traces and can be regenerated
exactly with `gen_trace.py` (repository root):

```bash
python gen_trace.py 0.7 1070 trace_4x4_load0.7_seed1070.txt                          # 4x4 (default topology)
python gen_trace.py 0.7 2271 trace_2x2_load0.7_seed2271.txt --leaves 2 --spines 2    # 2x2
```

## Format

One flow per line, `src dst start port size`: global server indices (leaf `l` holds servers `8l` to `8l+7`),
start time in seconds, a port that the simulator ignores (it assigns sequential ports), size in bytes. The flows
are grouped by source leaf, with a line holding only `-` between leaves, so a trace for L leaves has L groups.

The simulator does not read the topology from the trace and does not check it: pass `--leafCount` and
`--spineCount` (or use a checkpoint of the same topology). Line endings must be LF; `.gitattributes` keeps them so.
