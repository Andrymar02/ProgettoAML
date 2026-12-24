"""
Wrapper to run the official SplatPose pipeline (train_and_render.py) on a single MAD-Sim
class, from our repo, with our own paths and logging.

Why this file exists: the official code is a plain script with hardcoded relative paths
and no memory/timing logging, so we can't just call it and get what we need for the report.
This wraps it with subprocess so we don't touch/fork their code, times the whole run, polls
nvidia-smi for peak GPU memory in a background thread, and parses the metrics it prints to
stdout so we can append a row to results/metrics.csv like the project rules say.

Usage (run from anywhere, needs third_party/SplatPose set up by notebooks/00_setup_colab.ipynb
and the MAD-Sim / MAD-Sim_3dgs data prepared, see notebooks/part1_splatpose.ipynb):

    python src/splatpose/run_class.py --class 02Unicorn
    python src/splatpose/run_class.py --class 07Owl --gauss-iters 15000 --config iters_15k
"""

from __future__ import annotations

import argparse
import csv
import datetime
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

# repo root = two levels up from this file (src/splatpose/run_class.py -> src -> repo root)
REPO_ROOT = Path(__file__).resolve().parents[2]
SPLATPOSE_DIR = REPO_ROOT / "third_party" / "SplatPose"
METRICS_CSV = REPO_ROOT / "results" / "metrics.csv"

# regexes to grab the numbers train_and_render.py prints at the end of a run
# (see their script: "pixel ROCAUC: %.3f", "image ROCAUC: %.3f", "aupro: {au_pro}. and other au_roc: ...")
RE_PIXEL_AUROC = re.compile(r"pixel ROCAUC:\s*([0-9.]+)")
RE_IMAGE_AUROC = re.compile(r"image ROCAUC:\s*([0-9.]+)")
RE_AUPRO = re.compile(r"aupro:\s*([0-9]+\.[0-9]+)")


def poll_gpu_memory(stop_event: threading.Event, samples: list[int]) -> None:
    """Background thread: every 2s, ask nvidia-smi how much GPU memory is used (MiB).

    Just appends to `samples`, we take the max afterwards. If nvidia-smi isn't there
    (e.g. testing without a GPU) we just give up quietly instead of crashing the run.
    """
    while not stop_event.is_set():
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
                timeout=5,
            )
            # there can be more than one GPU line, take the max of this sample
            samples.append(max(int(x.strip()) for x in out.splitlines() if x.strip()))
        except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError):
            return  # no GPU / nvidia-smi not available, stop trying
        stop_event.wait(2.0)


def run_splatpose(
    classname: str,
    gauss_iters: int,
    k_refine: int,
    seed: int,
    prefix: str,
    data_path: str,
) -> tuple[str, float, float, float, float, int | None]:
    """Runs train_and_render.py for one class, returns (stdout, wall_seconds, image_auroc,
    pixel_auroc, aupro, peak_mem_mib). AUROC/aupro are NaN if we couldn't parse them.
    """
    if not SPLATPOSE_DIR.exists():
        raise FileNotFoundError(
            f"{SPLATPOSE_DIR} not found. Run notebooks/00_setup_colab.ipynb first "
            "(it clones the official SplatPose repo there)."
        )

    cmd = [
        sys.executable, "train_and_render.py",
        "-c", classname,
        "-data_path", data_path,
        "-gauss_iters", str(gauss_iters),
        "-k", str(k_refine),
        "-seed", str(seed),
        "-p", prefix,
        "-wandb", "0",  # we don't use wandb, we log to metrics.csv ourselves
    ]
    print(f"[run_class] launching: {' '.join(cmd)} (cwd={SPLATPOSE_DIR})")

    mem_samples: list[int] = []
    stop_polling = threading.Event()
    mem_thread = threading.Thread(target=poll_gpu_memory, args=(stop_polling, mem_samples), daemon=True)
    mem_thread.start()

    start = time.monotonic()
    proc = subprocess.Popen(
        cmd, cwd=SPLATPOSE_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    lines: list[str] = []
    # stream output live so we can see training progress instead of staring at a blank screen
    for line in proc.stdout:  # type: ignore[union-attr]
        print(line, end="")
        lines.append(line)
    proc.wait()
    elapsed = time.monotonic() - start

    stop_polling.set()
    mem_thread.join(timeout=5)

    if proc.returncode != 0:
        raise RuntimeError(f"train_and_render.py failed with exit code {proc.returncode}")

    full_output = "".join(lines)
    image_match = RE_IMAGE_AUROC.search(full_output)
    pixel_match = RE_PIXEL_AUROC.search(full_output)
    aupro_match = RE_AUPRO.search(full_output)

    image_auroc = float(image_match.group(1)) if image_match else float("nan")
    pixel_auroc = float(pixel_match.group(1)) if pixel_match else float("nan")
    aupro = float(aupro_match.group(1)) if aupro_match else float("nan")
    peak_mem = max(mem_samples) if mem_samples else None

    return full_output, elapsed, image_auroc, pixel_auroc, aupro, peak_mem


def append_to_metrics_csv(classname: str, parte: str, config: str, image_auroc: float,
                           pixel_auroc: float, aupro: float, autore: str) -> None:
    """Appends one row to results/metrics.csv, matching the columns everyone agreed on."""
    today = datetime.date.today().isoformat()
    with open(METRICS_CSV, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([classname, parte, config, image_auroc, pixel_auroc, aupro, today, autore])
    print(f"[run_class] appended row to {METRICS_CSV}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--class", dest="classname", default="02Unicorn",
                         help="MAD class code, e.g. 02Unicorn, 03Mallard, 07Owl, 16Cat")
    parser.add_argument("--gauss-iters", type=int, default=30000, help="3DGS training iterations")
    parser.add_argument("--k", type=int, default=175, help="pose refinement steps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-path", default="MAD-Sim_3dgs/",
                         help="dataset built by prepare_lego_ad.py, relative to third_party/SplatPose")
    parser.add_argument("--config", default="default",
                         help="label for the 'config' column in metrics.csv, e.g. default, iters_15k, views_100")
    parser.add_argument("--parte", default="parte1_riproduzione",
                         help="label for the 'parte' column in metrics.csv")
    parser.add_argument("--autore", default="Andrea")
    parser.add_argument("--skip-csv", action="store_true",
                         help="just print the numbers, don't touch metrics.csv (useful for quick tests)")
    args = parser.parse_args()

    prefix = f"{args.parte}_{args.config}"  # just used to name the wandb/result folder, not logged anywhere
    _, elapsed, image_auroc, pixel_auroc, aupro, peak_mem = run_splatpose(
        classname=args.classname,
        gauss_iters=args.gauss_iters,
        k_refine=args.k,
        seed=args.seed,
        prefix=prefix,
        data_path=args.data_path,
    )

    print("\n--- run_class.py summary (note these down for the report, not part of metrics.csv) ---")
    print(f"class: {args.classname} | config: {args.config}")
    print(f"wall time: {elapsed:.1f}s ({elapsed / 60:.1f} min)")
    print(f"peak GPU memory: {peak_mem} MiB" if peak_mem is not None else "peak GPU memory: n/a (no nvidia-smi)")
    print(f"image_auroc={image_auroc:.4f}  pixel_auroc={pixel_auroc:.4f}  aupro={aupro:.4f}")

    if not args.skip_csv:
        append_to_metrics_csv(
            classname=args.classname, parte=args.parte, config=args.config,
            image_auroc=image_auroc, pixel_auroc=pixel_auroc, aupro=aupro, autore=args.autore,
        )


if __name__ == "__main__":
    main()
