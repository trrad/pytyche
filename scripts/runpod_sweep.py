"""RunPod GPU pod orchestrator for calibration sweeps.

Launches GPU pods on RunPod to run calibration_sweep_v2.py in parallel
(default), monitors status (with progress), and collects results via
S3-compatible network volume API.

Default sweep script: calibration_sweep_v2.py (variable-DGP; production
default for SBC R(p) training). Use --sweep-script calibration_sweep.py
for prior-sensitivity studies (fixed templates, --sweep-hyperparams).

Subcommands:
  launch   — Create N pods (or attach to existing), each running a sweep partition
  status   — Pod status + per-worker progress from progress.json
  collect  — Download summaries from S3, aggregate locally (with chain merge)
  download — Download all result files (summaries + hw_metrics + run_log) from volume

Usage:
  # Launch 4 RTX 3090 pods for a sweep (tier-based)
  python runpod_sweep.py launch --tier 3090 \\
    --sweep-args "--n-configs 100 --scales 250000,500000,1000000 --num-chains 4"

  # Launch on 48GB for larger N
  python runpod_sweep.py launch --tier 48g \\
    --sweep-args "--n-configs 50 --scales 1500000,2000000,2500000 --num-chains 4"

  # Split 4 chains across 4 pods (1ch each, different chain seeds)
  python runpod_sweep.py launch --tier 3090 --n-workers 4 \\
    --sweep-args "--n-configs 20 --scales 3000000 --num-chains 1" \\
    --chain-group my_sweep

  # Check status with progress
  python runpod_sweep.py status --run-dir runs/sweep_20260311_120000

  # Collect summaries and aggregate (reads from network volume via S3)
  python runpod_sweep.py collect --run-dir runs/sweep_20260311_120000

  # Collect and merge split chains
  python runpod_sweep.py collect --run-dir runs/sweep_20260311_120000 --merge-chains

  # Collect from multiple S3 locations
  python runpod_sweep.py collect --from-s3 vol1:results/sweep_a vol2:results/sweep_b

  # Download everything (summaries + monitoring data)
  python runpod_sweep.py download --run-dir runs/sweep_20260311_120000

Requires:
  RUNPOD_API_KEY env var (or --api-key)
  RUNPOD_S3_ACCESS_KEY, RUNPOD_S3_SECRET_KEY env vars (for collect/download)
  RUNPOD_VOLUME_NAME env var (network volume name, acts as S3 bucket)
  pip install runpod boto3
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

NETWORK_VOLUME_MOUNT = "/workspace"
SCRIPT_ON_POD = "bash /opt/pytyche/entrypoint.sh"
DEFAULT_TEMPLATE_ID = "xe83aki3at"

# ---------------------------------------------------------------------------
# GPU tier configuration
# ---------------------------------------------------------------------------

# VRAM model — fitted to sweep measurements (500k–8M, 1–4 chains, 5% buffer).
# total_gb = 2.309 * N_m + num_chains * (0.972 + 2.544 * N_m)
# packed_4ch_max = safe max visitors at 85% VRAM budget with 4 chains.

TIER_CONFIGS: dict[str, dict] = {
    "local": {
        "gpu_type": None,  # no RunPod GPU
        "vram_gb": 16,
        "packed_4ch_max": 750_000,
        "description": "Local RTX 5000 16GB",
        "cost_hr": 0.0,
    },
    "3090": {
        "gpu_type": "NVIDIA GeForce RTX 3090",
        "vram_gb": 24,
        "packed_4ch_max": 1_300_000,
        "description": "RTX 3090 24GB",
        "cost_hr": 0.34,
        "regions": ["EU-CZ-1"],
    },
    "5090": {
        "gpu_type": "NVIDIA GeForce RTX 5090",
        "vram_gb": 32,
        "packed_4ch_max": 1_800_000,
        "description": "RTX 5090 32GB",
        "cost_hr": 0.54,
        "regions": ["EU-CZ-1"],
    },
    "4090": {
        "gpu_type": "NVIDIA GeForce RTX 4090",
        "vram_gb": 24,
        "packed_4ch_max": 1_300_000,
        "description": "RTX 4090 24GB — 72MB L2",
        "cost_hr": 0.69,
    },
    "pro6000": {
        "gpu_type": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
        "vram_gb": 96,
        "packed_4ch_max": 6_200_000,
        "description": "RTX Pro 6000 96GB — best VRAM/$",
        "cost_hr": 0.84,
        "regions": ["US-KS-2"],
    },
    "a100sxm": {
        "gpu_type": "NVIDIA A100-SXM4-80GB",
        "vram_gb": 80,
        "packed_4ch_max": 5_100_000,
        "description": "A100 SXM 80GB — 2 TB/s bandwidth",
        "cost_hr": 1.04,
        "regions": ["US-KS-2"],
    },
}


def parse_max_visitors_from_sweep_args(sweep_args: str) -> int:
    """Extract max visitor count from sweep args string."""
    import shlex

    tokens = shlex.split(sweep_args)
    for i, tok in enumerate(tokens):
        if tok == "--scales" and i + 1 < len(tokens):
            scales = [int(s.strip()) for s in tokens[i + 1].split(",")]
            return max(scales)
        if tok.startswith("--scales="):
            scales = [int(s.strip()) for s in tok.split("=", 1)[1].split(",")]
            return max(scales)
    return 250_000


def parse_num_chains_from_sweep_args(sweep_args: str) -> int:
    """Extract num_chains from sweep args string."""
    import shlex

    tokens = shlex.split(sweep_args)
    for i, tok in enumerate(tokens):
        if tok == "--num-chains" and i + 1 < len(tokens):
            return int(tokens[i + 1].split(",")[0])
        if tok.startswith("--num-chains="):
            return int(tok.split("=", 1)[1].split(",")[0])
    return 4


def get_runpod_api(api_key: str | None = None):
    """Import and configure runpod SDK."""
    try:
        import runpod
    except ImportError:
        print("Error: runpod package not installed. Run: pip install runpod", file=sys.stderr)
        sys.exit(1)

    key = api_key or os.environ.get("RUNPOD_API_KEY")
    if not key:
        print("Error: RUNPOD_API_KEY env var or --api-key required", file=sys.stderr)
        sys.exit(1)

    runpod.api_key = key
    return runpod


# ---------------------------------------------------------------------------
# S3 helpers (multi-region)
# ---------------------------------------------------------------------------


def get_s3_client(
    endpoint: str | None = None,
    region: str | None = None,
):
    """Create boto3 S3 client for RunPod network volume access.

    Parameters
    ----------
    endpoint :
        Override S3 endpoint URL. Falls back to RUNPOD_S3_ENDPOINT env var.
    region :
        Override S3 region. Falls back to RUNPOD_S3_REGION env var.
    """
    import boto3

    endpoint = endpoint or os.environ.get("RUNPOD_S3_ENDPOINT")
    access_key = os.environ.get("RUNPOD_S3_ACCESS_KEY")
    secret_key = os.environ.get("RUNPOD_S3_SECRET_KEY")
    region = region or os.environ.get("RUNPOD_S3_REGION")

    missing = []
    if not endpoint:
        missing.append("RUNPOD_S3_ENDPOINT")
    if not access_key:
        missing.append("RUNPOD_S3_ACCESS_KEY")
    if not secret_key:
        missing.append("RUNPOD_S3_SECRET_KEY")
    if not region:
        missing.append("RUNPOD_S3_REGION")
    if missing:
        print(f"Error: missing env vars: {', '.join(missing)}", file=sys.stderr)
        print("Generate S3 API keys at: RunPod Console -> Settings -> S3 API Keys", file=sys.stderr)
        sys.exit(1)

    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name=region,
    )


def get_volume_name() -> str:
    """Get RunPod network volume name (used as S3 bucket)."""
    name = os.environ.get("RUNPOD_VOLUME_NAME")
    if not name:
        print("Error: RUNPOD_VOLUME_NAME env var required (network volume name)", file=sys.stderr)
        sys.exit(1)
    return name


def _list_s3_objects(
    s3,
    bucket: str,
    prefix: str,
    progress: bool = False,
) -> list[dict]:
    """List all objects under a prefix using level-by-level traversal.

    RunPod S3 breaks on recursive pagination (returns infinite empty pages).
    Use Delimiter='/' to list one level at a time, then drill into each
    sub-prefix individually.
    """
    objects: list[dict] = []
    prefixes_to_scan = [prefix]

    while prefixes_to_scan:
        current = prefixes_to_scan.pop(0)
        resp = s3.list_objects_v2(
            Bucket=bucket, Prefix=current, Delimiter="/",
        )
        # Direct objects at this level
        for obj in resp.get("Contents", []):
            objects.append(obj)
        # Sub-prefixes to drill into
        for cp in resp.get("CommonPrefixes", []):
            prefixes_to_scan.append(cp["Prefix"])

        if progress and len(objects) > 0 and len(objects) % 20 == 0:
            print(f"  ... {len(objects)} objects found", flush=True)

    return objects


def _download_s3_objects(
    s3,
    bucket: str,
    objects: list[dict],
    prefix: str,
    local_dir: Path,
    progress: bool = False,
) -> int:
    """Download S3 objects preserving directory structure relative to prefix.

    Returns count of downloaded files.
    """
    count = 0
    total = len(objects)
    for obj in objects:
        key = obj["Key"]
        rel = key[len(prefix):].lstrip("/")
        if not rel:
            continue
        local_path = local_dir / rel
        local_path.parent.mkdir(parents=True, exist_ok=True)
        s3.download_file(bucket, key, str(local_path))
        count += 1
        if progress and count % 50 == 0:
            print(f"  ... downloaded {count}/{total} files", flush=True)
    return count


def _read_s3_json(s3, bucket: str, key: str) -> dict | None:
    """Read and parse a JSON file from S3. Returns None on failure."""
    try:
        response = s3.get_object(Bucket=bucket, Key=key)
        return json.loads(response["Body"].read())
    except Exception:
        return None


# ---------------------------------------------------------------------------
# launch
# ---------------------------------------------------------------------------


def cmd_launch(args: argparse.Namespace) -> None:
    """Launch N RunPod pods for a calibration sweep (or attach to existing)."""
    sweep_args = args.sweep_args
    n_workers = args.n_workers

    runpod = get_runpod_api(args.api_key)

    template_id = args.template_id or DEFAULT_TEMPLATE_ID
    volume_id = args.volume_id or os.environ.get("RUNPOD_VOLUME_NAME")
    if not volume_id:
        print("Error: --volume-id or RUNPOD_VOLUME_NAME env var required", file=sys.stderr)
        sys.exit(1)

    # Determine GPU type from tier or explicit override
    if args.gpu_type:
        gpu_type = args.gpu_type
    elif args.tier:
        tier = TIER_CONFIGS.get(args.tier)
        if not tier:
            print(f"Error: unknown tier '{args.tier}'. Options: {', '.join(TIER_CONFIGS)}", file=sys.stderr)
            sys.exit(1)
        if tier["gpu_type"] is None:
            print(f"Error: tier '{args.tier}' is local-only, no RunPod GPU", file=sys.stderr)
            sys.exit(1)
        gpu_type = tier["gpu_type"]
    else:
        # Default: pick based on max visitors
        max_visitors = parse_max_visitors_from_sweep_args(sweep_args)
        num_chains = parse_num_chains_from_sweep_args(sweep_args)
        # Find smallest tier that fits
        gpu_type = None
        for _, tier in TIER_CONFIGS.items():
            if tier["gpu_type"] is None:
                continue
            if tier["packed_4ch_max"] >= max_visitors or num_chains < 4:
                gpu_type = tier["gpu_type"]
                break
        if gpu_type is None:
            gpu_type = list(TIER_CONFIGS.values())[-1]["gpu_type"]

    # Create run directory
    timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_id = f"sweep_{timestamp}"
    run_dir = Path(args.run_dir) if args.run_dir else Path("runs") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # Results go to network volume under this run's namespace
    results_on_volume = f"{NETWORK_VOLUME_MOUNT}/results/{run_id}"

    # Chain-group mode: each worker gets a different --chain-seed-offset
    chain_group = args.chain_group

    print(f"Sweep configuration:")
    print(f"  Workers: {n_workers}")
    print(f"  GPU type: {gpu_type}")
    print(f"  Template: {template_id}")
    print(f"  Volume: {volume_id}")
    print(f"  Sweep args: {sweep_args}")
    print(f"  Run dir: {run_dir}")
    print(f"  Volume results: {results_on_volume}")
    print(f"  Cloud type: {'SPOT/COMMUNITY' if args.spot else 'ON-DEMAND'}")
    if chain_group:
        print(f"  Chain group: {chain_group} (split-chain mode)")

    pods = []
    for worker_id in range(n_workers):
        # Build the startup command for this worker
        worker_sweep_args = sweep_args
        if chain_group:
            worker_sweep_args += f" --chain-seed-offset {worker_id}"

        cmd = (
            f"{SCRIPT_ON_POD} "
            f"--worker-id {worker_id} --num-workers {n_workers} "
            f"{worker_sweep_args} "
            f"--output-dir {results_on_volume}"
        )

        pod_name = f"pytyche-sweep-w{worker_id}"

        create_kwargs = {
            "name": pod_name,
            "template_id": template_id,
            "gpu_type_id": gpu_type,
            "gpu_count": 1,
            "docker_args": cmd,
            "cloud_type": "COMMUNITY" if args.spot else "ALL",
            "network_volume_id": volume_id,
            "volume_mount_path": NETWORK_VOLUME_MOUNT,
            "env": {
                "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.95",
                **({"SWEEP_SCRIPT": args.sweep_script} if args.sweep_script != "calibration_sweep_v2.py" else {}),
            },
        }

        print(f"  Creating pod {pod_name}...")
        try:
            pod = runpod.create_pod(**create_kwargs)
            pod_info = {
                "pod_id": pod["id"],
                "name": pod_name,
                "worker_id": worker_id,
                "gpu_type": gpu_type,
                "status": "CREATED",
                "command": cmd,
            }
            if chain_group:
                pod_info["chain_seed_offset"] = worker_id
            pods.append(pod_info)
            print(f"    -> Pod {pod['id']} created")
        except Exception as e:
            print(f"    -> FAILED: {e}", file=sys.stderr)
            pods.append({
                "pod_id": None,
                "name": pod_name,
                "worker_id": worker_id,
                "error": str(e),
                "status": "FAILED",
            })

    # Save pod metadata
    meta = {
        "created_at": timestamp,
        "run_id": run_id,
        "n_workers": n_workers,
        "gpu_type": gpu_type,
        "template_id": template_id,
        "sweep_args": sweep_args,
        "volume_results_path": results_on_volume,
        "pods": pods,
    }
    if chain_group:
        meta["chain_group"] = chain_group

    meta_path = run_dir / "pods.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"\nPod metadata saved to {meta_path}")

    created = sum(1 for p in pods if p["status"] == "CREATED")
    failed = sum(1 for p in pods if p["status"] == "FAILED")
    print(f"\nSummary: {created} created, {failed} failed")
    if created > 0:
        print(f"\nAfter pods complete, collect results with:")
        print(f"  python runpod_sweep.py collect --run-dir {run_dir}")


# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------


def cmd_status(args: argparse.Namespace) -> None:
    """Check status of pods in a sweep run, including sweep progress."""
    runpod = get_runpod_api(args.api_key)

    run_dir = Path(args.run_dir)
    meta_path = run_dir / "pods.json"
    if not meta_path.exists():
        print(f"Error: {meta_path} not found", file=sys.stderr)
        sys.exit(1)

    meta = json.loads(meta_path.read_text())

    try:
        all_pods = runpod.get_pods()
    except Exception as e:
        print(f"Error fetching pods: {e}", file=sys.stderr)
        sys.exit(1)

    pod_status_map = {p["id"]: p for p in all_pods}

    print(f"Sweep: {run_dir}")
    print(f"Created: {meta['created_at']}")
    print(f"GPU: {meta['gpu_type']}")
    print(f"Workers: {meta['n_workers']}")
    if meta.get("chain_group"):
        print(f"Chain group: {meta['chain_group']} (split-chain mode)")
    print()

    # Try to read progress from S3
    progress_data: dict[str, dict] = {}
    try:
        s3 = get_s3_client()
        bucket = get_volume_name()
        run_id = meta.get("run_id", run_dir.name)
        prefix = f"results/{run_id}/"

        progress_key = f"{prefix}progress.json"
        progress = _read_s3_json(s3, bucket, progress_key)
        if progress:
            progress_data["sweep"] = progress
    except (SystemExit, Exception):
        # S3 not configured or unavailable — skip progress
        pass

    for pod_info in meta["pods"]:
        pod_id = pod_info.get("pod_id")
        if not pod_id:
            print(f"  w{pod_info['worker_id']}: LAUNCH_FAILED")
            continue

        live = pod_status_map.get(pod_id)
        if live:
            status = live.get("desiredStatus", "UNKNOWN")
            runtime = live.get("runtime", {})
            uptime = runtime.get("uptimeInSeconds", 0) if runtime else 0
            uptime_min = uptime // 60 if uptime else 0
            status_line = f"  w{pod_info['worker_id']}: {status} (pod {pod_id}, {uptime_min}m uptime)"
        else:
            status_line = f"  w{pod_info['worker_id']}: TERMINATED (pod {pod_id})"

        print(status_line)

    # Show sweep progress if available
    if "sweep" in progress_data:
        p = progress_data["sweep"]
        print()
        print("Progress:")
        print(f"  Completed: {p.get('completed', '?')}/{p.get('total', '?')}")
        if p.get("failed"):
            print(f"  Failed: {p['failed']}")
        if p.get("skipped"):
            print(f"  Skipped: {p['skipped']}")
        print(f"  Last config: {p.get('last_config', 'N/A')}")
        elapsed = p.get("elapsed_s", 0)
        remaining = p.get("estimated_remaining_s", 0)
        print(f"  Elapsed: {elapsed:.0f}s")
        if remaining > 0:
            print(f"  Estimated remaining: {remaining:.0f}s ({remaining/60:.0f}m)")
        if p.get("vram_skipped"):
            print(f"  VRAM-skipped configs: {len(p['vram_skipped'])}")


# ---------------------------------------------------------------------------
# collect
# ---------------------------------------------------------------------------


def cmd_collect(args: argparse.Namespace) -> None:
    """Download summary.json files from S3 and aggregate locally.

    Supports:
    - Single run: --run-dir with pods.json
    - Multiple S3 sources: --from-s3 bucket:prefix [bucket:prefix ...]
    - Chain merging: --merge-chains for split-chain recombination
    """
    # Multi-source S3 collection
    if args.from_s3:
        _cmd_collect_multi_s3(args)
        return

    run_dir = Path(args.run_dir)
    meta_path = run_dir / "pods.json"
    if not meta_path.exists():
        print(f"Error: {meta_path} not found", file=sys.stderr)
        sys.exit(1)

    meta = json.loads(meta_path.read_text())
    run_id = meta.get("run_id", run_dir.name)

    s3 = get_s3_client(
        endpoint=args.s3_endpoint,
        region=args.s3_region,
    )
    bucket = args.bucket or get_volume_name()
    prefix = f"results/{run_id}/"

    print(f"Listing objects in s3://{bucket}/{prefix} ...")
    all_objects = _list_s3_objects(s3, bucket, prefix, progress=True)

    if not all_objects:
        print("No results found on network volume yet.")
        print("Pods may still be running — check with: python runpod_sweep.py status --run-dir", run_dir)
        return

    # Filter to summary.json files only
    summary_objects = [o for o in all_objects if o["Key"].endswith("/summary.json")]
    print(f"Found {len(summary_objects)} summary.json files ({len(all_objects)} total objects)")

    # Download summaries
    results_dir = run_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    downloaded = _download_s3_objects(
        s3, bucket, summary_objects, prefix, results_dir, progress=True,
    )
    print(f"Downloaded {downloaded} summary files to {results_dir}/")

    # Merge split chains if requested
    if args.merge_chains:
        _merge_split_chains(results_dir)

    # Aggregate
    if downloaded > 0:
        print(f"\nAggregating {downloaded} results...")
        subprocess.run(
            [
                sys.executable, "scripts/calibration_sweep_v2.py",
                "--aggregate-only",
                "--output-dir", str(results_dir),
            ],
            check=True,
        )

    # Optionally terminate pods
    if args.terminate:
        runpod = get_runpod_api(args.api_key)
        print("\nTerminating pods...")
        for pod_info in meta["pods"]:
            pod_id = pod_info.get("pod_id")
            if pod_id:
                try:
                    runpod.terminate_pod(pod_id)
                    print(f"  -> Terminated pod {pod_id}")
                except Exception as e:
                    print(f"  -> Failed to terminate {pod_id}: {e}", file=sys.stderr)


def _cmd_collect_multi_s3(args: argparse.Namespace) -> None:
    """Collect from multiple S3 bucket:prefix locations."""
    run_dir = Path(args.run_dir) if args.run_dir else Path("runs") / "multi_collect"
    results_dir = run_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    total_downloaded = 0
    for source in args.from_s3:
        if ":" not in source:
            print(f"Error: --from-s3 format is 'bucket:prefix', got '{source}'", file=sys.stderr)
            sys.exit(1)
        bucket, prefix = source.split(":", 1)
        if not prefix.endswith("/"):
            prefix += "/"

        print(f"\nCollecting from s3://{bucket}/{prefix} ...")
        s3 = get_s3_client(
            endpoint=args.s3_endpoint,
            region=args.s3_region,
        )
        all_objects = _list_s3_objects(s3, bucket, prefix, progress=True)
        summary_objects = [o for o in all_objects if o["Key"].endswith("/summary.json")]
        print(f"  Found {len(summary_objects)} summaries")

        downloaded = _download_s3_objects(
            s3, bucket, summary_objects, prefix, results_dir, progress=True,
        )
        total_downloaded += downloaded

    print(f"\nTotal downloaded: {total_downloaded} summaries to {results_dir}/")

    if args.merge_chains:
        _merge_split_chains(results_dir)

    if total_downloaded > 0:
        print(f"\nAggregating {total_downloaded} results...")
        subprocess.run(
            [
                sys.executable, "scripts/calibration_sweep_v2.py",
                "--aggregate-only",
                "--output-dir", str(results_dir),
            ],
            check=True,
        )


# ---------------------------------------------------------------------------
# Split-chain merge
# ---------------------------------------------------------------------------


def _merge_split_chains(results_dir: Path) -> None:
    """Merge split-chain results: find matching config_ids, stack posteriors.

    Split-chain configs have _chain{N} suffix. Merging:
    1. Groups summaries by base config_id (without _chain{N})
    2. For each group with multiple chain batches, merges metrics
    3. Writes merged summary with chain_source: "split" metadata
    """
    # Find all summaries with chain suffix
    chain_pattern = re.compile(r"^(.+)_chain(\d+)$")
    groups: dict[str, list[tuple[int, dict]]] = {}

    for summary_path in sorted(results_dir.glob("*/summary.json")):
        config_id = summary_path.parent.name
        match = chain_pattern.match(config_id)
        if not match:
            continue
        base_id = match.group(1)
        chain_offset = int(match.group(2))
        with open(summary_path) as f:
            data = json.load(f)
        if "error" in data and "metrics" not in data:
            continue
        groups.setdefault(base_id, []).append((chain_offset, data))

    if not groups:
        print("No split-chain results to merge.")
        return

    merged_count = 0
    for base_id, chain_results in groups.items():
        if len(chain_results) < 2:
            continue

        chain_results.sort(key=lambda x: x[0])
        offsets = [r[0] for r in chain_results]
        summaries = [r[1] for r in chain_results]

        # Merge: average metrics across chain batches
        merged_metrics: dict[str, Any] = {}
        all_metric_keys = set()
        for s in summaries:
            all_metric_keys.update(s.get("metrics", {}).keys())

        import numpy as np
        for key in all_metric_keys:
            vals = [
                s["metrics"][key]
                for s in summaries
                if key in s.get("metrics", {}) and s["metrics"][key] is not None
            ]
            if not vals:
                continue
            try:
                arr = np.array(vals, dtype=float)
                merged_metrics[key] = float(arr.mean())
            except (ValueError, TypeError):
                # Non-numeric metric — take from first chain
                merged_metrics[key] = vals[0]

        # Build merged summary from first chain's structure
        merged = dict(summaries[0])
        merged["config_id"] = base_id
        merged["metrics"] = merged_metrics
        merged["chain_source"] = "split"
        merged["chain_offsets"] = offsets
        merged["num_chains"] = sum(
            s.get("num_chains", 1) for s in summaries
        )

        # Write merged summary
        merged_dir = results_dir / base_id
        merged_dir.mkdir(parents=True, exist_ok=True)
        (merged_dir / "summary.json").write_text(
            json.dumps(merged, indent=2, default=str) + "\n"
        )
        merged_count += 1

    print(f"Merged {merged_count} split-chain configs ({sum(len(v) for v in groups.values())} chain batches)")


# ---------------------------------------------------------------------------
# download
# ---------------------------------------------------------------------------


def cmd_download(args: argparse.Namespace) -> None:
    """Download all result files from network volume via S3."""
    run_dir = Path(args.run_dir)
    meta_path = run_dir / "pods.json"
    if not meta_path.exists():
        print(f"Error: {meta_path} not found", file=sys.stderr)
        sys.exit(1)

    meta = json.loads(meta_path.read_text())
    run_id = meta.get("run_id", run_dir.name)

    s3 = get_s3_client(
        endpoint=args.s3_endpoint,
        region=args.s3_region,
    )
    bucket = args.bucket or get_volume_name()
    prefix = f"results/{run_id}/"

    print(f"Listing all objects in s3://{bucket}/{prefix} ...")
    all_objects = _list_s3_objects(s3, bucket, prefix, progress=True)

    if not all_objects:
        print("No results found on network volume.")
        return

    total_bytes = sum(o.get("Size", 0) for o in all_objects)
    print(f"Found {len(all_objects)} files ({total_bytes / 1024 / 1024:.1f} MB)")

    results_dir = run_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    downloaded = _download_s3_objects(
        s3, bucket, all_objects, prefix, results_dir, progress=True,
    )
    print(f"Downloaded {downloaded} files to {results_dir}/")

    # Show breakdown
    summaries = list(results_dir.glob("*/summary.json"))
    hw_metrics = list(results_dir.glob("*/hw_metrics.csv"))
    hw_dmon = list(results_dir.glob("*/hw_dmon.csv"))
    run_logs = list(results_dir.glob("*/run_log.jsonl"))
    print(f"  summary.json: {len(summaries)}")
    print(f"  hw_metrics.csv: {len(hw_metrics)}")
    print(f"  hw_dmon.csv: {len(hw_dmon)}")
    print(f"  run_log.jsonl: {len(run_logs)}")


# ---------------------------------------------------------------------------
# push-scripts
# ---------------------------------------------------------------------------


def cmd_push_scripts(args: argparse.Namespace) -> None:
    """Upload local scripts/ directory to network volume via S3."""
    s3 = get_s3_client(
        endpoint=args.s3_endpoint,
        region=args.s3_region,
    )
    bucket = args.bucket or get_volume_name()

    scripts_dir = Path(__file__).parent
    py_files = sorted(scripts_dir.glob("*.py"))

    if not py_files:
        print("No .py files found in scripts/ directory.", file=sys.stderr)
        sys.exit(1)

    print(f"Uploading {len(py_files)} scripts to s3://{bucket}/scripts/ ...")
    for py_file in py_files:
        key = f"scripts/{py_file.name}"
        s3.upload_file(str(py_file), bucket, key)
        print(f"  {py_file.name} -> s3://{bucket}/{key}")

    print(f"\nUploaded {len(py_files)} files. Pods will use volume scripts on next start.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RunPod GPU pod orchestrator for calibration sweeps",
    )
    parser.add_argument(
        "--api-key", type=str, default=None,
        help="RunPod API key (default: RUNPOD_API_KEY env var)",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # Shared S3 args for collect/download
    def _add_s3_args(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--s3-endpoint", type=str, default=None,
            help="Override S3 endpoint URL (default: RUNPOD_S3_ENDPOINT env var)",
        )
        p.add_argument(
            "--s3-region", type=str, default=None,
            help="Override S3 region (default: RUNPOD_S3_REGION env var)",
        )
        p.add_argument(
            "--bucket", type=str, default=None,
            help="Override S3 bucket (default: RUNPOD_VOLUME_NAME env var)",
        )

    # launch
    p_launch = sub.add_parser("launch", help="Launch GPU pods for a sweep")
    p_launch.add_argument(
        "--n-workers", type=int, default=4,
        help="Number of pods (default: 4)",
    )
    p_launch.add_argument(
        "--tier", type=str, default=None,
        choices=list(TIER_CONFIGS.keys()),
        help="GPU tier for pod selection",
    )
    p_launch.add_argument(
        "--template-id", type=str, default=None,
        help=f"RunPod template ID (default: {DEFAULT_TEMPLATE_ID})",
    )
    p_launch.add_argument(
        "--sweep-args", type=str, required=True,
        help='Sweep args passed to calibration_sweep.py',
    )
    p_launch.add_argument(
        "--gpu-type", type=str, default=None,
        help="Override GPU type selection",
    )
    p_launch.add_argument(
        "--volume-id", type=str, default=None,
        help="Network volume ID (default: RUNPOD_VOLUME_NAME env var)",
    )
    p_launch.add_argument(
        "--spot", action="store_true",
        help="Use spot/community pricing",
    )
    p_launch.add_argument(
        "--run-dir", type=str, default=None,
        help="Run directory (default: auto-timestamped)",
    )
    p_launch.add_argument(
        "--chain-group", type=str, default=None,
        help="Chain group name for split-chain mode (each worker gets different --chain-seed-offset)",
    )
    p_launch.add_argument(
        "--sweep-script", type=str, default="calibration_sweep_v2.py",
        help="Script name to run on pod (default: calibration_sweep_v2.py; use calibration_sweep.py for prior-sensitivity studies)",
    )

    # status
    p_status = sub.add_parser("status", help="Check pod status + progress")
    p_status.add_argument(
        "--run-dir", type=str, required=True,
        help="Run directory with pods.json",
    )

    # collect
    p_collect = sub.add_parser(
        "collect",
        help="Collect summaries from network volume via S3 and aggregate",
    )
    p_collect.add_argument(
        "--run-dir", type=str, default=None,
        help="Run directory with pods.json",
    )
    p_collect.add_argument(
        "--terminate", action="store_true",
        help="Terminate pods after collection",
    )
    p_collect.add_argument(
        "--merge-chains", action="store_true",
        help="Merge split-chain results (match by base config_id)",
    )
    p_collect.add_argument(
        "--from-s3", nargs="*", default=None,
        help="S3 sources as bucket:prefix (for cross-run collection)",
    )
    _add_s3_args(p_collect)

    # download
    p_download = sub.add_parser(
        "download",
        help="Download all results from network volume via S3",
    )
    p_download.add_argument(
        "--run-dir", type=str, required=True,
        help="Run directory with pods.json",
    )
    _add_s3_args(p_download)

    # push-scripts
    p_push = sub.add_parser(
        "push-scripts",
        help="Upload local scripts/ to network volume via S3",
    )
    _add_s3_args(p_push)

    args = parser.parse_args()

    if args.command == "launch":
        cmd_launch(args)
    elif args.command == "status":
        cmd_status(args)
    elif args.command == "collect":
        cmd_collect(args)
    elif args.command == "download":
        cmd_download(args)
    elif args.command == "push-scripts":
        cmd_push_scripts(args)


if __name__ == "__main__":
    main()
