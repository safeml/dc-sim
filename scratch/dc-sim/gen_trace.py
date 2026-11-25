"""Held-out trace with the same generator as dc-sim.cc training traffic (install_applications):
per server, Poisson arrivals from t=0 until --end (35 s), rate = load*server_rate/(8*mean_size)/oversubscription per s
(oversubscription = servers*server_rate / (spines*links*spine_rate), 1 at the 4x4 defaults),
size ~ Exponential(mean 300000 B) truncated to int, destination uniform over servers of other leaves.
Format: 'src dst start port size' per flow, one block per source leaf, blocks separated by '-'.
usage: gen_trace.py <load> <seed> <out> [--leaves 4 --spines 4 --servers 8 --links 1 --server-rate 5e6 --spine-rate 10e6
       --mean-size 300000 --end 35]"""
import argparse, numpy as np
p = argparse.ArgumentParser()
p.add_argument("load", type=float)
p.add_argument("seed", type=int)
p.add_argument("out")
p.add_argument("--leaves", type=int, default=4)
p.add_argument("--spines", type=int, default=4, help="only used for the oversubscription ratio")
p.add_argument("--servers", type=int, default=8, help="servers per leaf")
p.add_argument("--links", type=int, default=1, help="links per leaf-spine pair (oversubscription ratio only)")
p.add_argument("--server-rate", type=float, default=5e6, help="leaf-server link rate, bit/s")
p.add_argument("--spine-rate", type=float, default=10e6, help="leaf-spine link rate, bit/s")
p.add_argument("--mean-size", type=int, default=300000, help="mean flow size, bytes")
p.add_argument("--end", type=float, default=35.0, help="flow launch end time, s")
a = p.parse_args()
load, seed, out = a.load, a.seed, a.out
L, S, AVG, END = a.leaves, a.servers, a.mean_size, a.end
oversub = S * a.server_rate / (a.spine_rate * a.spines * a.links)
rate = load * a.server_rate * S / oversub / (8 * AVG) / S
rng = np.random.default_rng(seed)
blocks, port, n, tot = [], 10000, 0, 0
for leaf in range(L):
    lines = []
    for i in range(S):
        src = leaf * S + i
        t = rng.exponential(1 / rate)
        while t < END:
            port += 1
            dst = src
            while leaf * S <= dst < leaf * S + S:
                dst = int(rng.integers(0, S * L))
            size = int(rng.exponential(AVG))
            lines.append(f"{src} {dst} {t:g} {port} {size}")
            n += 1; tot += size
            t += rng.exponential(1 / rate)
    blocks.append("\n".join(lines))
open(out, "w", newline="\n").write("\n-\n".join(blocks) + "\n")
print(f"{out}: load {load} seed {seed} flows {n} mean size {tot / n:.0f} B, offered {tot * 8 / END / (S * L * a.server_rate):.3f} of server capacity")
