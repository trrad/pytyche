"""Tiny hardware sampler — captures per-spawn-worker CPU+NUMA placement
during the in-flight phase profile run.

No special tools needed (no perf/pcm-memory/numastat). Reads /proc and
/sys directly.

Outputs JSONL to ``bench/runs/hw_samples_<timestamp>.jsonl`` with one
record per sample interval, containing:

- per spawn_main PID: utime+stime, last CPU, NUMA node (0/1), VmRSS
- per NUMA node: aggregate CPU% (over interval), MemFree

Usage:
    python bench/runs/sample_hw.py --interval 5 --duration 3600
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def read_cpu_to_node() -> dict[int, int]:
    """Build core_id -> NUMA node mapping from /sys."""
    node_root = Path("/sys/devices/system/node")
    out: dict[int, int] = {}
    for node_dir in sorted(node_root.glob("node*")):
        try:
            node_id = int(node_dir.name.replace("node", ""))
        except ValueError:
            continue
        cpulist = (node_dir / "cpulist").read_text().strip()
        for span in cpulist.split(","):
            if "-" in span:
                lo, hi = span.split("-")
                for i in range(int(lo), int(hi) + 1):
                    out[i] = node_id
            else:
                out[int(span)] = node_id
    return out


def find_spawn_workers() -> list[int]:
    """Return PIDs whose cmdline contains 'spawn_main'."""
    out = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmdline = (entry / "cmdline").read_text().replace("\x00", " ")
        except Exception:
            continue
        if "spawn_main" in cmdline:
            out.append(int(entry.name))
    return out


def read_proc_stat(pid: int) -> dict | None:
    """Pull /proc/<pid>/stat fields we care about."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            line = f.read()
    except FileNotFoundError:
        return None
    # Comm is in parens and may contain spaces — handle carefully.
    lparen = line.index("(")
    rparen = line.rindex(")")
    fields = line[rparen + 2:].split()
    # fields[11] = utime ticks, fields[12] = stime, fields[36] = processor
    # See `man proc` (offset by 2 because comm+state are pre-paren).
    return {
        "utime_ticks": int(fields[11]),
        "stime_ticks": int(fields[12]),
        "last_cpu": int(fields[36]),
        "state": fields[0],
    }


def read_proc_status_rss_mb(pid: int) -> float | None:
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024  # KB → MB
    except FileNotFoundError:
        pass
    return None


def read_node_meminfo(node_id: int) -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        with open(f"/sys/devices/system/node/node{node_id}/meminfo") as f:
            for line in f:
                parts = line.split()
                if "MemTotal:" in line:
                    out["total_kb"] = int(parts[3])
                elif "MemFree:" in line:
                    out["free_kb"] = int(parts[3])
                elif "MemUsed:" in line:
                    out["used_kb"] = int(parts[3])
    except FileNotFoundError:
        pass
    return out


def read_proc_stat_cpu_per_core() -> list[tuple[int, int]]:
    """Return list of (cpu_id, busy_ticks_total) per core."""
    out: list[tuple[int, int]] = []
    with open("/proc/stat") as f:
        for line in f:
            if line.startswith("cpu") and line[3].isdigit():
                parts = line.split()
                cpu_id = int(parts[0][3:])
                # user nice system idle iowait irq softirq steal guest guest_nice
                vals = [int(x) for x in parts[1:]]
                busy = sum(vals[:3]) + sum(vals[5:8])  # exclude idle/iowait
                out.append((cpu_id, busy))
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", type=float, default=5.0)
    parser.add_argument("--duration", type=float, default=3600.0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    out_path = Path(
        args.out or REPO / "bench" / "runs"
        / f"hw_samples_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cpu_to_node = read_cpu_to_node()
    n_nodes = max(cpu_to_node.values()) + 1
    n_cpus = max(cpu_to_node.keys()) + 1
    clk_tck = os.sysconf("SC_CLK_TCK")
    print(f"[hwsample] cpus={n_cpus} nodes={n_nodes} clk_tck={clk_tck} → {out_path}")

    t_start = time.time()
    prev_pid_ticks: dict[int, tuple[int, int]] = {}  # pid -> (utime+stime, sample_time)
    prev_core_ticks: dict[int, int] = {}

    while time.time() - t_start < args.duration:
        sample_t = time.time()
        sample_dt = args.interval  # nominal; could measure actual

        # Per-spawn-worker stats
        worker_records = []
        pids = find_spawn_workers()
        for pid in pids:
            ps = read_proc_stat(pid)
            if ps is None:
                continue
            ticks = ps["utime_ticks"] + ps["stime_ticks"]
            prev = prev_pid_ticks.get(pid)
            cpu_pct = None
            if prev is not None:
                d_ticks = ticks - prev[0]
                d_t = sample_t - prev[1]
                cpu_pct = (d_ticks / clk_tck) / d_t * 100 if d_t > 0 else None
            prev_pid_ticks[pid] = (ticks, sample_t)
            worker_records.append({
                "pid": pid,
                "last_cpu": ps["last_cpu"],
                "numa_node": cpu_to_node.get(ps["last_cpu"], -1),
                "cpu_pct": cpu_pct,
                "rss_mb": read_proc_status_rss_mb(pid),
                "state": ps["state"],
            })

        # Per-core busy delta → aggregated per NUMA node
        per_core = read_proc_stat_cpu_per_core()
        node_busy_delta_pct: list[float] = [0.0] * n_nodes
        node_core_count: list[int] = [0] * n_nodes
        for cpu_id, busy in per_core:
            prev_busy = prev_core_ticks.get(cpu_id)
            if prev_busy is not None:
                d = busy - prev_busy
                pct = (d / clk_tck) / sample_dt * 100  # 0-100 per core
                node_id = cpu_to_node.get(cpu_id, -1)
                if 0 <= node_id < n_nodes:
                    node_busy_delta_pct[node_id] += pct
                    node_core_count[node_id] += 1
            prev_core_ticks[cpu_id] = busy

        node_records = []
        for node_id in range(n_nodes):
            avg_pct = (
                node_busy_delta_pct[node_id] / node_core_count[node_id]
                if node_core_count[node_id] else 0.0
            )
            mem = read_node_meminfo(node_id)
            node_records.append({
                "node_id": node_id,
                "n_cores": node_core_count[node_id],
                "avg_cpu_pct": avg_pct,
                "total_cpu_pct": node_busy_delta_pct[node_id],
                "mem_total_kb": mem.get("total_kb"),
                "mem_free_kb": mem.get("free_kb"),
                "mem_used_kb": mem.get("used_kb"),
            })

        rec = {
            "ts": sample_t,
            "exp_id": os.environ.get("BENCH_EXP_ID", ""),
            "n_workers": len(worker_records),
            "workers": worker_records,
            "nodes": node_records,
        }
        with open(out_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

        time.sleep(args.interval)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
