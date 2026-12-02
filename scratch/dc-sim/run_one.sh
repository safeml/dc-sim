#!/bin/bash
# One benchmark run in its own folder, so that runs can go in parallel and each keeps its per-flow results_*.log.
#
# usage: run_one.sh <out dir> <label> <run> <mode> [args...]
#   mode Conga | ECMP: the simulator alone, with --randomSeed=<run> --simSeed=<run>;
#        args are simulator flags, e.g. --enableFlowFile=true --flowFile=<trace> --leafCount=3 --spineCount=2
#   mode policy: eval_policy.py through ns3-gym (simulator seed random); args are eval_policy.py flags, e.g.
#        --policy=model --perdest --model=<ckpt> --flowfile=<trace>   or   --policy=uniform --perdest --n-leaf 3 --n-spine 2
#        --run and --label are added
# Every run appends one JSON line (policy, run, fct, nflows) to <out dir>/results.jsonl; fct is null if the run failed.
# results.jsonl is never cleared: delete it (or use a new out dir) to start from scratch.
# The run folder is <out dir>/run_<label>_<run>. Parallel example:
#   for i in $(seq 1 16); do echo "out Conga $i Conga --enableFlowFile=true --flowFile=$T"; done | xargs -P 8 -L 1 ./run_one.sh
# With xargs -L 1 a line must not end with a space (e.g. an empty variable), or it is joined with the next line.
#
# Environment: NS3_ROOT (ns-3 tree, default: the tree holding this script in scratch/<folder>, else ~/dc-sim), PROG (scratch program, default dc-sim),
# PY (Python with ns3gym, default: the python3 of the active venv, or the first on PATH),
# SRC (folder holding eval_policy.py and ppo_cleanrl.py, default $NS3_ROOT/scratch/$PROG), TMO (timeout per run in s, default 3600).
OUT=$(realpath -m "$1"); LBL=$2; i=$3; MODE=$4; shift 4
if [ -z "$NS3_ROOT" ]; then
  NS3_ROOT=$(realpath -m "$(dirname "$(realpath "$0")")/../..")
  [ -x "$NS3_ROOT/ns3" ] || NS3_ROOT=$HOME/dc-sim   # a copy of this script outside an ns-3 tree
fi
PROG=${PROG:-dc-sim}
PY=${PY:-$(command -v python3)}; SRC=${SRC:-$NS3_ROOT/scratch/$PROG}; TMO=${TMO:-3600}
if [ "$MODE" = policy ] && ! "$PY" -c "import ns3gym, gym, torch, tyro, numpy" 2>/dev/null; then
  echo "run_one.sh: '$PY' lacks ns3gym, gym, torch, tyro or numpy; activate the venv or set PY" >&2; exit 1
fi
BIN=$NS3_ROOT/build/scratch/$PROG/ns3.39-$PROG-default
[ -x "$BIN" ] || { echo "run_one.sh: no simulator at $BIN; build it (./ns3 build) or set NS3_ROOT" >&2; exit 1; }
T=$OUT/run_${LBL}_$i
mkdir -p "$T"; cd "$T" || exit 1
rm -f "$T"/results_*.log   # a reused folder must not report the previous run
export LD_LIBRARY_PATH=$NS3_ROOT/build/lib:$LD_LIBRARY_PATH
if [ "$MODE" = policy ]; then
  # Ns3Env starts the simulator with "./ns3 run <folder name> ..." from the parent of the working folder:
  # a small ns3 stand-in there runs the binary directly
  W=$T/$PROG; mkdir -p "$W"
  printf '%s\n' '#!/bin/bash' '[ "$1" = "run" ] || exit 0' 'shift' \
    "ARGS=\"\"; for a in \$*; do case \"\$a\" in $PROG|--no-build) ;; *) ARGS=\"\$ARGS \$a\";; esac; done" \
    "exec \"$BIN\" \$ARGS" > "$T/ns3"
  chmod +x "$T/ns3"; cp "$SRC/eval_policy.py" "$SRC/ppo_cleanrl.py" "$W/"; cd "$W"
  timeout $TMO "$PY" eval_policy.py --run=$i --label=$LBL --out=$OUT/results.jsonl "$@" > "$T/eval.log" 2>&1
  E=$?; echo "EXIT $E" > "$T/status.log"
  # eval_policy.py writes its JSON line only when it completes; record a failed run as null
  [ $E -ne 0 ] && printf '{"policy": "%s", "run": %s, "fct": null, "nflows": null}\n' "$LBL" "$i" >> "$OUT/results.jsonl"
  for p in $(pgrep -f "$PROG-default"); do [ "$(readlink /proc/$p/cwd)" = "$T" ] && kill $p; done
  rm -rf "$W" "$T/ns3"
else
  timeout $TMO "$BIN" --runMode=$MODE "$@" --randomSeed=$i --simSeed=$i > "$T/sim.log" 2>&1
  echo "EXIT $?" > "$T/status.log"
  # same JSON line as eval_policy.py: fct is wt on the summary line of results_<mode>.log, nflows its flow lines
  R=$T/results_${MODE,,}.log; FCT=""; NF=null
  L=$(tail -n 1 "$R" 2>/dev/null)
  case "$L" in
    "#wb="*) FCT=$(printf '%s\n' "$L" | sed -n 's/.*wt=\([0-9.eE+-]*\).*/\1/p'); NF=$(grep -c -v -e '^#' -e '^$' "$R") ;;
  esac
  printf '{"policy": "%s", "run": %s, "fct": %s, "nflows": %s}\n' "$LBL" "$i" "${FCT:-null}" "$NF" >> "$OUT/results.jsonl"
fi
rm -f "$T"/Leaf_*.log
