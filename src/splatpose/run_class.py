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
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

# repo root = two levels up from this file (src/splatpose/run_class.py -> src -> repo root)
REPO_ROOT = Path(__file__).resolve().parents[2]
SPLATPOSE_DIR = REPO_ROOT / "third_party" / "SplatPose"
METRICS_CSV = REPO_ROOT / "results" / "metrics.csv"

# Default place to back up splats, same Drive folder structure the notebooks set up.
# If it's not there (e.g. running outside Colab, or Drive not mounted) we just skip the
# backup instead of crashing - better to still get the run's numbers than nothing.
DEFAULT_DRIVE_BACKUP_ROOT = Path("/content/drive/MyDrive/AML_project/splats")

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


def sync_result_dir(result_dir: Path, backup_dir: Path | None) -> None:
    """Copies result_dir (the splat + logs for one run) to backup_dir, e.g. Drive.

    Swallows the "doesn't exist yet" case (training hasn't written anything out yet) and
    any OS-level copy error, since this runs both repeatedly during training and once at
    the very end - a transient failure shouldn't kill the run, we just try again later.
    """
    if backup_dir is None or not result_dir.exists():
        return
    try:
        backup_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(result_dir, backup_dir, dirs_exist_ok=True)
    except OSError as e:
        print(f"[run_class] drive backup copy failed, will retry: {e}")


def backup_loop(stop_event: threading.Event, result_dir: Path, backup_dir: Path | None, interval: float = 60.0) -> None:
    """Background thread: re-syncs result_dir to backup_dir every `interval` seconds.

    This is the actual fix for losing a whole run when Colab's free GPU quota cuts out
    mid-training/mid-pose-estimation: without this, nothing touches Drive until the
    process finishes cleanly, so a hard cutoff loses everything. With this, whatever was
    on disk up to ~60s before the cutoff is already safe on Drive.
    """
    while not stop_event.is_set():
        sync_result_dir(result_dir, backup_dir)
        stop_event.wait(interval)
    sync_result_dir(result_dir, backup_dir)  # one last sync right before we stop


def restore_from_backup(result_dir: Path, backup_dir: Path | None) -> None:
    """Copies a previous backup (e.g. from Drive) into result_dir, if result_dir doesn't
    already have a trained splat on this (fresh) VM.

    Used with --skip-training to resume after a GPU quota cutoff without re-training:
    a new Colab VM has an empty local disk, so the splat has to come back from Drive
    before train_and_render.py's "-train 0" can find it and skip straight to pose
    estimation.
    """
    if backup_dir is None:
        return
    if (result_dir / "point_cloud").exists():
        return  # already have a local splat (e.g. same VM as training), nothing to do
    if not backup_dir.exists():
        print(f"[run_class] WARNING: --skip-training given but nothing found at {backup_dir} "
              "to restore - train_and_render.py will likely fail to find a saved model.")
        return
    print(f"[run_class] restoring splat from {backup_dir} to {result_dir}")
    result_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(backup_dir, result_dir, dirs_exist_ok=True)


def export_contract_artifacts(result_dir: Path, classname: str, config: str) -> None:
    """Copies the data-contract exports (poses/renders/anomaly maps, written locally by
    train_and_render.py under result_dir - see the notebook's patches cell) to their Drive
    home: poses/, renders/, anomaly_maps/, siblings of splats/ under AML_project/, not
    nested inside it like the splat backup is. Same hardcoded Colab Drive path as
    DEFAULT_DRIVE_BACKUP_ROOT, just one level up (its parent).
    """
    drive_root = DEFAULT_DRIVE_BACKUP_ROOT.parent  # .../AML_project
    if not drive_root.exists():
        print("[run_class] Drive non montato, salto l'export di poses/renders/anomaly_maps")
        return

    poses_file = result_dir / "test_poses.pt"
    if poses_file.exists():
        dest = drive_root / "poses" / classname / config
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(poses_file, dest / "test_poses.pt")
        print(f"[run_class] poses copiate in {dest}")

    renders_dir = result_dir / "renders"
    if renders_dir.exists():
        dest = drive_root / "renders" / classname / config
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copytree(renders_dir, dest, dirs_exist_ok=True)
        print(f"[run_class] renders copiati in {dest}")

    anomaly_maps_dir = result_dir / "anomaly_maps"
    if anomaly_maps_dir.exists():
        dest = drive_root / "anomaly_maps" / classname / config
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copytree(anomaly_maps_dir, dest, dirs_exist_ok=True)
        print(f"[run_class] anomaly maps copiate in {dest}")


def run_splatpose(
    classname: str,
    gauss_iters: int,
    k_refine: int,
    seed: int,
    prefix: str,
    data_path: str,
    backup_dir: Path | None,
    config: str = "default",
    skip_training: bool = False,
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
    if skip_training:
        # "-train 0": official script looks for an already-saved model instead of
        # training from scratch. Only useful once the splat already exists somewhere
        # (locally, or restored from backup_dir below) at the exact iteration it expects.
        cmd += ["-train", "0"]
    print(f"[run_class] launching: {' '.join(cmd)} (cwd={SPLATPOSE_DIR})")

    # train_and_render.py builds this exact path itself (see its result_dir), we need to
    # know it too so we can keep copying it to Drive while the run is still going.
    result_dir = SPLATPOSE_DIR / data_path / f"results_{prefix}_{seed}" / classname
    if skip_training:
        restore_from_backup(result_dir, backup_dir)
    if backup_dir is not None:
        print(f"[run_class] backing up {result_dir} to {backup_dir} every 60s")

    mem_samples: list[int] = []
    stop_polling = threading.Event()
    mem_thread = threading.Thread(target=poll_gpu_memory, args=(stop_polling, mem_samples), daemon=True)
    mem_thread.start()

    stop_backup = threading.Event()
    backup_thread = threading.Thread(
        target=backup_loop, args=(stop_backup, result_dir, backup_dir), daemon=True,
    )
    backup_thread.start()

    start = time.monotonic()
    try:
        proc = subprocess.Popen(
            cmd, cwd=SPLATPOSE_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        lines: list[str] = []
        # stream output live so we can see training progress instead of staring at a blank screen
        for line in proc.stdout:  # type: ignore[union-attr]
            print(line, end="")
            lines.append(line)
        proc.wait()
    finally:
        # always sync once more at the end, success or failure/exception - this is what
        # saves a partially-finished run (e.g. training done, pose estimation crashed)
        stop_backup.set()
        backup_thread.join(timeout=120)
    elapsed = time.monotonic() - start

    stop_polling.set()
    mem_thread.join(timeout=5)

    if proc.returncode != 0:
        raise RuntimeError(f"train_and_render.py failed with exit code {proc.returncode}")

    export_contract_artifacts(result_dir, classname, config)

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
    parser.add_argument("--backup-dir", default=None,
                         help="where to keep syncing the splat while training runs, e.g. a Drive path. "
                              f"Defaults to {DEFAULT_DRIVE_BACKUP_ROOT} if that exists, else no backup.")
    parser.add_argument("--no-backup", action="store_true",
                         help="disable the periodic Drive backup entirely (not recommended on Colab: "
                              "a GPU quota cutoff mid-run loses everything without it)")
    parser.add_argument("--skip-training", action="store_true",
                         help="skip 3DGS training and reuse an already-trained splat (restored from "
                              "--backup-dir/Drive if not already on this VM), then go straight to pose "
                              "estimation + detection. Use this to resume after a GPU quota cutoff that "
                              "happened after training had already finished.")
    args = parser.parse_args()

    if args.no_backup:
        backup_dir = None
    elif args.backup_dir is not None:
        backup_dir = Path(args.backup_dir) / args.classname / args.config
    elif DEFAULT_DRIVE_BACKUP_ROOT.parent.exists():
        backup_dir = DEFAULT_DRIVE_BACKUP_ROOT / args.classname / args.config
    else:
        print("[run_class] WARNING: no Drive backup dir found/given, splat will only live on this "
              "VM's disk until the run finishes. Pass --backup-dir to fix this.")
        backup_dir = None

    prefix = f"{args.parte}_{args.config}"  # just used to name the wandb/result folder, not logged anywhere
    _, elapsed, image_auroc, pixel_auroc, aupro, peak_mem = run_splatpose(
        classname=args.classname,
        gauss_iters=args.gauss_iters,
        k_refine=args.k,
        seed=args.seed,
        prefix=prefix,
        data_path=args.data_path,
        backup_dir=backup_dir,
        config=args.config,
        skip_training=args.skip_training,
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
