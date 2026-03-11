"""RunPod GPU pod orchestrator for calibration sweeps.

Launches GPU pods on RunPod to run calibration_sweep.py in parallel,
monitors status, and collects results via S3-compatible network volume API.

Subcommands:
  launch   — Create N pods, each running a partition of the sweep manifest
  status   — Poll pod status for a sweep run
  collect  — Download summary.json files from network volume via S3, aggregate locally
  download — Download all result files (summaries + hw_metrics + run_log) from volume

Usage:
  # Launch 4 RTX 4090 pods for a sweep
  python runpod_sweep.py launch \\
    --n-workers 4 \\
    --sweep-args "--n-configs 10 --scales 250000,500000 --seeds 42,123,456"

  # Check status
  python runpod_sweep.py status --run-dir runs/sweep_20260311_120000

  # Collect summaries and aggregate (no pods needed — reads from network volume)
  python runpod_sweep.py collect --run-dir runs/sweep_20260311_120000

  # Download everything (summaries + monitoring data)
  python runpod_sweep.py download --run-dir runs/sweep_20260311_120000

Requires:
  RUNPOD_API_KEY env var (or --api-key)
  RUNPOD_S3_ACCESS_KEY, RUNPOD_S3_SECRET_KEY, RUNPOD_S3_ENDPOINT env vars (for collect/download)
  RUNPOD_VOLUME_NAME env var (network volume name, acts as S3 bucket)
  pip install runpod boto3
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

NETWORK_VOLUME_MOUNT = "/workspace"
SCRIPT_ON_POD = "python /opt/pytyche/scripts/calibration_sweep.py"
DEFAULT_TEMPLATE_ID = "xe83aki3at"

# GPU tier routing by max visitor count (single-chain — always cost-optimal)
# VRAM model: ~1 GB base + 4.1 GB × (N/1M) per chain
# Workload is latency-bound (random-access tree traversal), not bandwidth-saturated.
# L2 cache size matters more than memory bandwidth for this access pattern.
GPU_TIERS = [
    # (max_visitors, gpu_type, gpu_count, description)
    (5_000_000, "NVIDIA GeForce RTX 4090", 1, "RTX 4090 24GB — 72 MB L2, best cache/$"),
    (11_000_000, "NVIDIA L40S", 1, "L40S 48GB — 96 MB L2, largest cache"),
    (19_000_000, "NVIDIA A100 80GB PCIe", 1, "A100 80GB — only option by VRAM"),
]

DEFAULT_GPU = "NVIDIA GeForce RTX 4090"


def select_gpu_type(max_visitors: int) -> str:
    """Select GPU type based on max visitor count in the sweep."""
    for threshold, gpu_type, _, _ in GPU_TIERS:
        if max_visitors <= threshold:
            return gpu_type
    return GPU_TIERS[-1][1]  # largest available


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
    # Default assumption if --scales not found
    return 250_000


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


def get_s3_client():
    """Create boto3 S3 client for RunPod network volume access."""
    import boto3

    endpoint = os.environ.get("RUNPOD_S3_ENDPOINT")
    access_key = os.environ.get("RUNPOD_S3_ACCESS_KEY")
    secret_key = os.environ.get("RUNPOD_S3_SECRET_KEY")
    region = os.environ.get("RUNPOD_S3_REGION")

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


# ---------------------------------------------------------------------------
# launch
# ---------------------------------------------------------------------------


def cmd_launch(args: argparse.Namespace) -> None:
    """Launch N RunPod pods for a calibration sweep."""
    runpod = get_runpod_api(args.api_key)

    template_id = args.template_id or DEFAULT_TEMPLATE_ID
    volume_id = args.volume_id or os.environ.get("RUNPOD_VOLUME_NAME")
    if not volume_id:
        print("Error: --volume-id or RUNPOD_VOLUME_NAME env var required", file=sys.stderr)
        sys.exit(1)
    sweep_args = args.sweep_args
    n_workers = args.n_workers

    # Determine GPU type
    if args.gpu_type:
        gpu_type = args.gpu_type
    else:
        max_visitors = parse_max_visitors_from_sweep_args(sweep_args)
        gpu_type = select_gpu_type(max_visitors)

    # Create run directory
    timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_id = f"sweep_{timestamp}"
    run_dir = Path(args.run_dir) if args.run_dir else Path("runs") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # Results go to network volume under this run's namespace
    results_on_volume = f"{NETWORK_VOLUME_MOUNT}/results/{run_id}"

    print(f"Sweep configuration:")
    print(f"  Workers: {n_workers}")
    print(f"  GPU type: {gpu_type}")
    print(f"  Template: {template_id}")
    print(f"  Volume: {volume_id}")
    print(f"  Sweep args: {sweep_args}")
    print(f"  Run dir: {run_dir}")
    print(f"  Volume results: {results_on_volume}")
    print(f"  Cloud type: {'SPOT/COMMUNITY' if args.spot else 'ON-DEMAND'}")

    pods = []
    for worker_id in range(n_workers):
        # Build the startup command for this worker
        # --gfr-backend comes from sweep_args (not hardcoded)
        cmd = (
            f"{SCRIPT_ON_POD} "
            f"--worker-id {worker_id} --num-workers {n_workers} "
            f"{sweep_args} "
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
    """Check status of pods in a sweep run."""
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

    # Build lookup by pod ID
    pod_status_map = {p["id"]: p for p in all_pods}

    print(f"Sweep: {run_dir}")
    print(f"Created: {meta['created_at']}")
    print(f"GPU: {meta['gpu_type']}")
    print(f"Workers: {meta['n_workers']}")
    print()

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
            print(f"  w{pod_info['worker_id']}: {status} (pod {pod_id}, {uptime_min}m uptime)")
        else:
            print(f"  w{pod_info['worker_id']}: TERMINATED (pod {pod_id})")


# ---------------------------------------------------------------------------
# S3 helpers
# ---------------------------------------------------------------------------


def _list_s3_objects(s3, bucket: str, prefix: str) -> list[dict]:
    """List all objects under a prefix, handling pagination."""
    objects = []
    kwargs = {"Bucket": bucket, "Prefix": prefix}
    while True:
        response = s3.list_objects_v2(**kwargs)
        objects.extend(response.get("Contents", []))
        if not response.get("IsTruncated"):
            break
        kwargs["ContinuationToken"] = response["NextContinuationToken"]
    return objects


def _download_s3_objects(
    s3,
    bucket: str,
    objects: list[dict],
    prefix: str,
    local_dir: Path,
) -> int:
    """Download S3 objects preserving directory structure relative to prefix.

    Returns count of downloaded files.
    """
    count = 0
    for obj in objects:
        key = obj["Key"]
        # Strip prefix to get relative path
        rel = key[len(prefix):].lstrip("/")
        if not rel:
            continue
        local_path = local_dir / rel
        local_path.parent.mkdir(parents=True, exist_ok=True)
        s3.download_file(bucket, key, str(local_path))
        count += 1
    return count


# ---------------------------------------------------------------------------
# collect
# ---------------------------------------------------------------------------


def cmd_collect(args: argparse.Namespace) -> None:
    """Download summary.json files from network volume via S3 and aggregate locally."""
    run_dir = Path(args.run_dir)
    meta_path = run_dir / "pods.json"
    if not meta_path.exists():
        print(f"Error: {meta_path} not found", file=sys.stderr)
        sys.exit(1)

    meta = json.loads(meta_path.read_text())
    run_id = meta.get("run_id", run_dir.name)

    s3 = get_s3_client()
    bucket = get_volume_name()
    prefix = f"results/{run_id}/"

    print(f"Listing objects in s3://{bucket}/{prefix} ...")
    all_objects = _list_s3_objects(s3, bucket, prefix)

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

    downloaded = _download_s3_objects(s3, bucket, summary_objects, prefix, results_dir)
    print(f"Downloaded {downloaded} summary files to {results_dir}/")

    # Aggregate
    if downloaded > 0:
        print(f"\nAggregating {downloaded} results...")
        subprocess.run(
            [
                sys.executable, "scripts/calibration_sweep.py",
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

    s3 = get_s3_client()
    bucket = get_volume_name()
    prefix = f"results/{run_id}/"

    print(f"Listing all objects in s3://{bucket}/{prefix} ...")
    all_objects = _list_s3_objects(s3, bucket, prefix)

    if not all_objects:
        print("No results found on network volume.")
        return

    total_bytes = sum(o.get("Size", 0) for o in all_objects)
    print(f"Found {len(all_objects)} files ({total_bytes / 1024 / 1024:.1f} MB)")

    results_dir = run_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    downloaded = _download_s3_objects(s3, bucket, all_objects, prefix, results_dir)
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

    # launch
    p_launch = sub.add_parser("launch", help="Launch GPU pods for a sweep")
    p_launch.add_argument("--n-workers", type=int, default=4, help="Number of pods (default: 4)")
    p_launch.add_argument("--template-id", type=str, default=None, help=f"RunPod template ID (default: {DEFAULT_TEMPLATE_ID})")
    p_launch.add_argument(
        "--sweep-args", type=str, required=True,
        help='Sweep args passed to calibration_sweep.py (e.g. "--n-configs 10 --scales 250000")',
    )
    p_launch.add_argument("--gpu-type", type=str, default=None, help="Override GPU type selection")
    p_launch.add_argument("--volume-id", type=str, default=None, help="Network volume ID (default: RUNPOD_VOLUME_NAME env var)")
    p_launch.add_argument("--spot", action="store_true", help="Use spot/community pricing")
    p_launch.add_argument("--run-dir", type=str, default=None, help="Run directory (default: auto-timestamped)")

    # status
    p_status = sub.add_parser("status", help="Check pod status for a sweep")
    p_status.add_argument("--run-dir", type=str, required=True, help="Run directory with pods.json")

    # collect
    p_collect = sub.add_parser("collect", help="Collect summaries from network volume via S3 and aggregate")
    p_collect.add_argument("--run-dir", type=str, required=True, help="Run directory with pods.json")
    p_collect.add_argument("--terminate", action="store_true", help="Terminate pods after collection")

    # download
    p_download = sub.add_parser("download", help="Download all results from network volume via S3")
    p_download.add_argument("--run-dir", type=str, required=True, help="Run directory with pods.json")

    args = parser.parse_args()

    if args.command == "launch":
        cmd_launch(args)
    elif args.command == "status":
        cmd_status(args)
    elif args.command == "collect":
        cmd_collect(args)
    elif args.command == "download":
        cmd_download(args)


if __name__ == "__main__":
    main()
