#!/usr/bin/env python3
"""Tables from IGANET_SCALING lines of the MPI scaling test.

Usage: analyze.py [--rtol 1e-8] LOGFILE...

Reads every line that starts with IGANET_SCALING, groups the runs by
(device, optimizer, mode, threads, points) and prints, per group and
sorted by ranks, time per step, speedup, parallel efficiency and the
split of the step time. Strong scaling compares at fixed points; weak
scaling reports the efficiency t(1)/t(R). The loss gate requires equal
final losses within --rtol for every strong-scaling group (the problem
does not change with the rank count) and for repeated runs of a rank
count; weak scaling changes the problem and is exempt. The exit status
is 1 if the gate fails.
"""
import argparse
import sys
from collections import defaultdict


def parse(path):
    runs = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith("IGANET_SCALING"):
                continue
            kv = dict(item.split("=", 1) for item in line.split()[1:])
            for key in ("ranks", "threads", "points_global", "points_per_rank",
                        "parameters", "steps", "bytes_per_step", "pack"):
                kv[key] = int(kv[key])
            for key in ("t_fwd_bwd", "t_reduce", "t_update", "t_step", "loss"):
                kv[key] = float(kv[key])
            kv["file"] = path
            runs.append(kv)
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rtol", type=float, default=1e-8)
    ap.add_argument("logs", nargs="+")
    args = ap.parse_args()

    runs = []
    for path in args.logs:
        runs.extend(parse(path))
    if not runs:
        print("no IGANET_SCALING lines found", file=sys.stderr)
        return 2

    groups = defaultdict(list)
    for r in runs:
        key = (r["device"], r["optimizer"], r["mode"], r["threads"], r["pack"],
               r["points_per_rank"] if r["mode"] == "weak" else r["points_global"])
        groups[key].append(r)

    failed = False
    for key in sorted(groups):
        device, opt, mode, threads, pack, pts = key
        rs = sorted(groups[key], key=lambda r: r["ranks"])
        base = min(rs, key=lambda r: r["ranks"])
        print(f"\n== device={device} optimizer={opt} mode={mode} "
              f"threads/rank={threads} pack={pack} "
              f"{'points/rank' if mode == 'weak' else 'points'}={pts} "
              f"parameters={base['parameters']}")
        print(f"{'ranks':>5} {'t_step[s]':>10} {'speedup':>8} {'eff':>6} "
              f"{'fwd+bwd':>8} {'reduce':>8} {'update':>8} {'bytes/step':>11} "
              f"{'loss':>22} {'dloss':>9}")
        for r in rs:
            ratio = base["t_step"] / r["t_step"]
            if mode == "strong":
                speedup = ratio
                eff = ratio * base["ranks"] / r["ranks"]
            else:
                speedup = ratio * r["ranks"] / base["ranks"]
                eff = ratio
            tot = r["t_fwd_bwd"] + r["t_reduce"] + r["t_update"]
            share = [100 * r[k] / tot if tot > 0 else 0.0
                     for k in ("t_fwd_bwd", "t_reduce", "t_update")]
            dloss = abs(r["loss"] - base["loss"]) / abs(base["loss"])
            gate = ""
            if mode == "strong" and dloss > args.rtol:
                gate = " FAIL"
                failed = True
            print(f"{r['ranks']:>5} {r['t_step']:>10.4f} {speedup:>8.2f} "
                  f"{eff:>6.2f} {share[0]:>7.1f}% {share[1]:>7.1f}% "
                  f"{share[2]:>7.1f}% {r['bytes_per_step']:>11d} "
                  f"{r['loss']:>22.15e} {dloss:>9.1e}{gate}")
        if mode == "weak":
            print("loss gate: not applied (the problem grows with the ranks)")
        else:
            print(f"loss gate (rtol={args.rtol:g}): "
                  f"{'FAILED' if any(r is not None and abs(r['loss'] - base['loss']) / abs(base['loss']) > args.rtol for r in rs) else 'passed'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
