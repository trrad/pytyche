"""RunPod GPU pod orchestrator for calibration sweeps.

Launches GPU pods on RunPod to run calibration_sweep.py in parallel,
monitors status, and collects results.

Subcommands:
  launch   — Create N pods, each running a partition of the sweep manifest
  status   — Poll pod status for a sweep run
  collect  — Rsync results from pods and aggregate

Usage:
  # Launch 4 RTX 4090 pods for a sweep
  python runpod_sweep.py launch \
    --n-workers 4 \
    --image registry.gitlab.com/tradcliffe2/stoa-stack/pytyche-gpu:latest \
    --sweep-args "--n-configs 10 --scales 250000,500000 --seeds 42,123,456"

  # Check status
  python runpod_sweep.py status --run-dir runs/sweep_20260311_120000

  # Collect results and optionally terminate pods
  python runpod_sweep.py collect --run-dir runs/sweep_20260311_120000 --terminate

Requires:
  RUNPOD_API_KEY env var (or --api-key)
  pip install runpod
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

RESULTS_DIR_ON_POD = "/workspace/pytyche/results"
SCRIPT_ON_POD = "python scripts/calibration_sweep.py"

# GPU tier routing by max visitor count
GPU_TIERS = [
    # (max_visitors, gpu_type, gpu_count, description)
    (2_000_000, "NVIDIA GeForce RTX 4090", 1, "RTX 4090 24GB — best bandwidth/$"),
    (5_000_000, "NVIDIA A40", 1, "A40 48GB"),
    (10_000_000, "NVIDIA A100 80GB PCIe", 1, "A100 80GB"),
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


# ---------------------------------------------------------------------------
# launch
# ---------------------------------------------------------------------------


def cmd_launch(args: argparse.Namespace) -> None:
    """Launch N RunPod pods for a calibration sweep."""
    runpod = get_runpod_api(args.api_key)

    image = args.image or os.environ.get("PYTYCHE_GPU_IMAGE")
    if not image:
        print("Error: --image or PYTYCHE_GPU_IMAGE env var required", file=sys.stderr)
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
    run_dir = Path(args.run_dir) if args.run_dir else Path("runs") / f"sweep_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"Sweep configuration:")
    print(f"  Workers: {n_workers}")
    print(f"  GPU type: {gpu_type}")
    print(f"  Image: {image}")
    print(f"  Sweep args: {sweep_args}")
    print(f"  Run dir: {run_dir}")
    print(f"  Cloud type: {'SPOT/COMMUNITY' if args.spot else 'ON-DEMAND'}")

    pods = []
    for worker_id in range(n_workers):
        # Build the startup command for this worker
        cmd = (
            f"cd /workspace/pytyche && "
            f"{SCRIPT_ON_POD} "
            f"--worker-id {worker_id} --num-workers {n_workers} "
            f"{sweep_args} "
            f"--output-dir {RESULTS_DIR_ON_POD} "
            f"--gfr-backend cpu"
        )

        pod_name = f"pytyche-sweep-w{worker_id}"

        create_kwargs = {
            "name": pod_name,
            "image_name": image,
            "gpu_type_id": gpu_type,
            "gpu_count": 1,
            "volume_in_gb": 20,
            "container_disk_in_gb": 40,
            "docker_args": cmd,
            "cloud_type": "COMMUNITY" if args.spot else "ALL",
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
            print(f"    → Pod {pod['id']} created")
        except Exception as e:
            print(f"    → FAILED: {e}", file=sys.stderr)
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
        "n_workers": n_workers,
        "gpu_type": gpu_type,
        "image": image,
        "sweep_args": sweep_args,
        "pods": pods,
    }
    meta_path = run_dir / "pods.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"\nPod metadata saved to {meta_path}")

    created = sum(1 for p in pods if p["status"] == "CREATED")
    failed = sum(1 for p in pods if p["status"] == "FAILED")
    print(f"\nSummary: {created} created, {failed} failed")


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
# collect
# ---------------------------------------------------------------------------


def cmd_collect(args: argparse.Namespace) -> None:
    """Collect results from pods and aggregate."""
    run_dir = Path(args.run_dir)
    meta_path = run_dir / "pods.json"
    if not meta_path.exists():
        print(f"Error: {meta_path} not found", file=sys.stderr)
        sys.exit(1)

    meta = json.loads(meta_path.read_text())

    # Collect results from each pod via runpodctl or SSH
    # RunPod pods expose SSH on a dynamic port — use runpodctl for file transfer
    results_dir = run_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    for pod_info in meta["pods"]:
        pod_id = pod_info.get("pod_id")
        if not pod_id:
            continue

        worker_id = pod_info["worker_id"]
        print(f"Collecting from w{worker_id} (pod {pod_id})...")

        # Use runpodctl to receive files
        # runpodctl receive requires the pod to have sent first, so use SSH
        try:
            result = subprocess.run(
                [
                    "runpodctl", "ssh", pod_id,
                    "--", f"tar -czf - -C {RESULTS_DIR_ON_POD} .",
                ],
                capture_output=True,
                timeout=300,
            )
            if result.returncode == 0:
                # Extract tar to results dir
                extract = subprocess.run(
                    ["tar", "-xzf", "-", "-C", str(results_dir)],
                    input=result.stdout,
                    capture_output=True,
                )
                if extract.returncode == 0:
                    print(f"  → Collected results from w{worker_id}")
                else:
                    print(f"  → Extract failed: {extract.stderr.decode()}", file=sys.stderr)
            else:
                print(f"  → SSH failed: {result.stderr.decode()}", file=sys.stderr)
                print(f"    Try manual collection: runpodctl ssh {pod_id}")
        except FileNotFoundError:
            print(f"  → runpodctl not found. Install: https://github.com/runpod/runpodctl")
            print(f"    Or manually rsync from pod {pod_id}")
        except subprocess.TimeoutExpired:
            print(f"  → Timeout collecting from w{worker_id}")

    # Aggregate collected results
    summary_count = len(list(results_dir.glob("*/summary.json")))
    if summary_count > 0:
        print(f"\nAggregating {summary_count} results...")
        subprocess.run(
            [
                sys.executable, "scripts/calibration_sweep.py",
                "--aggregate-only",
                "--output-dir", str(results_dir),
            ],
            check=True,
        )
    else:
        print("\nNo results found to aggregate.")

    # Optionally terminate pods
    if args.terminate:
        runpod = get_runpod_api(args.api_key)
        print("\nTerminating pods...")
        for pod_info in meta["pods"]:
            pod_id = pod_info.get("pod_id")
            if pod_id:
                try:
                    runpod.terminate_pod(pod_id)
                    print(f"  → Terminated pod {pod_id}")
                except Exception as e:
                    print(f"  → Failed to terminate {pod_id}: {e}", file=sys.stderr)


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
    p_launch.add_argument("--image", type=str, default=None, help="Container image (or PYTYCHE_GPU_IMAGE env)")
    p_launch.add_argument(
        "--sweep-args", type=str, required=True,
        help='Sweep args passed to calibration_sweep.py (e.g. "--n-configs 10 --scales 250000")',
    )
    p_launch.add_argument("--gpu-type", type=str, default=None, help="Override GPU type selection")
    p_launch.add_argument("--spot", action="store_true", help="Use spot/community pricing")
    p_launch.add_argument("--run-dir", type=str, default=None, help="Run directory (default: auto-timestamped)")

    # status
    p_status = sub.add_parser("status", help="Check pod status for a sweep")
    p_status.add_argument("--run-dir", type=str, required=True, help="Run directory with pods.json")

    # collect
    p_collect = sub.add_parser("collect", help="Collect results from pods")
    p_collect.add_argument("--run-dir", type=str, required=True, help="Run directory with pods.json")
    p_collect.add_argument("--terminate", action="store_true", help="Terminate pods after collection")

    args = parser.parse_args()

    if args.command == "launch":
        cmd_launch(args)
    elif args.command == "status":
        cmd_status(args)
    elif args.command == "collect":
        cmd_collect(args)


if __name__ == "__main__":
    main()
