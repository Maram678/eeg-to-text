"""Run the README commands on Kaggle and collect the small result files.

From the repository root inside a Kaggle kernel:

    python scripts/kaggle_run.py prep     # CPU: tests, feature cache, split reports, short pass
    python scripts/kaggle_run.py gpu      # GPU (2 x T4): train and evaluate the configurations

The ZuCo task files are found by name under /kaggle/input. For each configuration a small
configuration file is written next to the shipped ones; it only sets the data paths and the output
folder and takes everything else from the shipped file. Checkpoints stay in
/kaggle/working/outputs; metrics, histories, predictions, logs and the commands that were run are
copied to /kaggle/working/results after every step, so an interrupted run keeps what it finished.
"""

import argparse
import datetime
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml

INPUT = Path("/kaggle/input")
WORKING = Path("/kaggle/working")
RESULTS = WORKING / "results"
OUTPUTS = WORKING / "outputs"
CACHE = Path("/tmp/eeg2text_cache")
REPO = Path(__file__).resolve().parents[1]

# ZuCo 1.0 SR, NR, TSR and ZuCo 2.0 NR, in the order of the notebooks. The ZuCo 2.0 file is
# stored in two parts split by subject; both parts are read as separate task files.
TASK_PATTERNS = [
    r"task1-SR-dataset\.pickle",
    r"task2-NR-dataset\.pickle",
    r"task3-TSR-dataset\.pickle",
    r"task2-NR-2.*dataset\.pickle",
]
CONFIGS = {
    "default": "default.yaml",
    "bart_base": "bart_base.yaml",
    "bart_large": "bart_large.yaml",
}
START = time.time()
LOCK = threading.Lock()


def log(message):
    with LOCK:
        print(f"[{time.time() - START:7.0f}s] {message}", flush=True)


# Kaggle notebook whose output holds the two ZuCo 2.0 NR parts; used only when they are not
# attached to the kernel. kagglehub runs with the kernel's own session, so no key is needed.
NR2_SOURCE = "masry1/task-3-nr-v2-tsr-pickle-files"


def _scan(folder, found):
    for path in sorted(Path(folder).rglob("*.pickle")):
        for index, pattern in enumerate(TASK_PATTERNS):
            if re.fullmatch(pattern, path.name) and path not in found.get(index, []):
                found.setdefault(index, []).append(path)


def find_task_files():
    """Locate the task pickles under /kaggle/input by file name."""
    found = {}
    _scan(INPUT, found)
    if 3 not in found:
        log(f"ZuCo 2.0 NR files are not attached; fetching the output of {NR2_SOURCE}")
        try:
            import kagglehub

            _scan(kagglehub.notebook_output_download(NR2_SOURCE), found)
        except Exception as error:  # noqa: BLE001 - reported and then treated as missing
            log(f"fetching failed: {error!r}")
    missing = [TASK_PATTERNS[i] for i in range(len(TASK_PATTERNS)) if i not in found]
    if missing:
        raise FileNotFoundError(f"task files not found under {INPUT}: {missing}")
    for index in range(3):
        if len(found[index]) != 1:
            raise RuntimeError(f"expected one file for {TASK_PATTERNS[index]}: {found[index]}")

    def first_subject(path):
        numbers = re.findall(r"\d+", path.name.replace("task2-NR-2", ""))
        return int(numbers[0]) if numbers else -1

    parts = sorted(found[3], key=first_subject)
    if len(parts) != 2:
        raise RuntimeError(f"expected the two ZuCo 2.0 NR parts: {parts}")
    return [str(found[i][0]) for i in range(3)] + [str(path) for path in parts]


def write_config(name, shipped, task_files, output_dir, train=None, eval_=None):
    """Write configs/_kaggle_<name>.yaml on top of a shipped configuration."""
    config = {
        "base": shipped,
        "data": {"task_files": task_files, "cache_dir": str(CACHE)},
        "train": {"output_dir": str(output_dir), **(train or {})},
    }
    if eval_:
        config["eval"] = eval_
    path = REPO / "configs" / f"_kaggle_{name}.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


class Recorder:
    """Run commands, tee their output to a log and record what ran, when and how it ended."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.commands = []

    def run(self, args, log_name, gpu=None, timeout=None, stdout_file=None):
        env = dict(os.environ, PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2")
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        shown = " ".join(f'"{a}"' if " " in a else a for a in args)
        log(f"$ {shown}" + (f"   (GPU {gpu})" if gpu is not None else ""))
        entry = {"command": shown, "started": _now(), "gpu": gpu}
        start = time.time()
        output = []
        with open(self.folder / log_name, "a", encoding="utf-8") as log_file:
            process = subprocess.Popen(
                args, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            )
            timer = None
            if timeout is not None:
                timer = threading.Timer(max(timeout, 1), process.kill)
                timer.start()
            for line in process.stdout:
                log_file.write(line)
                output.append(line)
                if not line.startswith("  ") or "epoch" in line or "evaluated" in line:
                    log(f"{log_name}: {line.rstrip()}")
            process.wait()
            if timer is not None:
                timer.cancel()
        entry.update(
            finished=_now(),
            seconds=round(time.time() - start, 1),
            returncode=process.returncode,
            killed_at_deadline=timer is not None and process.returncode == -9,
        )
        self.commands.append(entry)
        _write_json(self.folder / "commands.json", {"commands": self.commands})
        text = "".join(output)
        if stdout_file:
            Path(stdout_file).write_text(text, encoding="utf-8")
        return process.returncode, text


def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _write_json(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def environment():
    info = {"python": platform.python_version(), "date": _now(), "cpu_count": os.cpu_count()}
    try:
        import torch
        import transformers

        info["torch"] = torch.__version__
        info["transformers"] = transformers.__version__
        info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except ImportError as error:
        info["import_error"] = str(error)
    return info


def last_json(text):
    """The JSON object printed at the end of the data command."""
    start = 0 if text.startswith("{") else text.rindex("\n{\n") + 1
    return json.loads(text[start:])


def build_cache(recorder, config_path):
    """Build the dedup cache and record both split reports."""
    code, text = recorder.run(
        [sys.executable, "-m", "eeg2text.data", "--config", str(config_path)], "data.log"
    )
    if code != 0:
        raise RuntimeError("building the cache failed")
    _write_json(RESULTS / "data" / "split_dedup.json", last_json(text))
    code, text = recorder.run(
        [
            sys.executable,
            "-m",
            "eeg2text.data",
            "--config",
            str(config_path),
            "--split",
            "index",
            "--report-only",
        ],
        "data.log",
    )
    if code == 0:
        _write_json(RESULTS / "data" / "split_index_report_only.json", last_json(text))


def copy_results(output_dir, target):
    target.mkdir(parents=True, exist_ok=True)
    for pattern in ("history.json", "metrics_*.json", "predictions_*.jsonl"):
        for path in Path(output_dir).glob(pattern):
            shutil.copy2(path, target / path.name)


def evaluate_all(recorder, name, checkpoint, gpu, deadline, batch_size, extra=()):
    """Free generation, noise baseline and teacher-forced scores on the test subset."""
    for flags in ([], ["--noise-baseline"], ["--teacher-forcing"]):
        size = batch_size
        while True:
            remaining = deadline - time.time()
            if remaining < 60:
                log(f"{name}: no time left for evaluation {flags}")
                return
            args = [
                sys.executable,
                "-m",
                "eeg2text.evaluate",
                "--checkpoint",
                str(checkpoint),
                "--batch-size",
                str(size),
                "--log-every",
                "10",
                *flags,
                *extra,
            ]
            code, text = recorder.run(args, f"{name}_evaluate.log", gpu=gpu, timeout=remaining)
            if code == 0:
                break
            if "OutOfMemory" in text and size > 1:
                size //= 2
                log(f"{name}: out of memory, evaluating again with batch size {size}")
                continue
            log(f"{name}: evaluation {flags} failed with code {code}")
            break
        copy_results(Path(checkpoint).parent, RESULTS / name)


def train_and_evaluate(recorder, name, config_path, output_dir, gpu, deadline, eval_batch):
    remaining = deadline - time.time()
    code, _ = recorder.run(
        [sys.executable, "-m", "eeg2text.train", "--config", str(config_path), "--resume"],
        f"{name}_train.log",
        gpu=gpu,
        timeout=remaining,
    )
    copy_results(output_dir, RESULTS / name)
    if code != 0:
        log(f"{name}: training stopped with code {code}; resume.pt allows continuing later")
        return False
    evaluate_all(recorder, name, output_dir / "best.pt", gpu, deadline, eval_batch)
    return True


def stage_prep(args):
    recorder = Recorder(RESULTS / "prep")
    _write_json(RESULTS / "prep" / "environment.json", environment())
    task_files = find_task_files()
    log(f"task files: {task_files}")
    code, _ = recorder.run([sys.executable, "-m", "pytest", "-q"], "pytest.log")
    log(f"pytest exit code {code}")
    configs = {
        name: write_config(name, shipped, task_files, OUTPUTS / "smoke" / name)
        for name, shipped in CONFIGS.items()
    }
    build_cache(recorder, configs["default"])
    # A short pass on real data with each language model: two training and two dev batches of
    # four sentences, then the three evaluations on the first four test sentences.
    for name, shipped in CONFIGS.items():
        output_dir = OUTPUTS / "smoke" / name
        config_path = write_config(
            f"smoke_{name}",
            shipped,
            task_files,
            output_dir,
            train={"epochs": 1, "batch_size": 4, "max_batches": 2, "log_every": 1},
        )
        code, _ = recorder.run(
            [sys.executable, "-m", "eeg2text.train", "--config", str(config_path)],
            f"smoke_{name}.log",
        )
        if code != 0:
            log(f"smoke {name}: training failed")
            continue
        evaluate_all(
            recorder,
            f"smoke_{name}",
            output_dir / "best.pt",
            None,
            time.time() + 3600,
            4,
            extra=("--limit", "4"),
        )
        shutil.rmtree(output_dir, ignore_errors=True)
    shutil.rmtree(OUTPUTS, ignore_errors=True)


def stage_gpu(args):
    deadline = START + args.hours * 3600
    recorder = Recorder(RESULTS / "gpu")
    info = environment()
    _write_json(RESULTS / "gpu" / "environment.json", info)
    subprocess.run(["nvidia-smi"], check=False)
    log(f"CUDA devices: {info.get('gpus')}")
    if len(info.get("gpus", [])) < 2:
        raise SystemExit("this stage needs two CUDA devices (Kaggle 'GPU T4 x2'); stopping")
    task_files = find_task_files()
    log(f"task files: {task_files}")
    # Continue from an earlier, interrupted run if its outputs are attached.
    if args.resume_from:
        source = Path(args.resume_from)
        for path in source.rglob("*"):
            if path.is_file() and path.suffix in (".pt", ".json", ".jsonl"):
                target = WORKING / path.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
        log(f"copied earlier outputs from {source}")
    configs, outputs = {}, {}
    for name, shipped in CONFIGS.items():
        outputs[name] = OUTPUTS / name
        configs[name] = write_config(name, shipped, task_files, outputs[name])
    build_cache(recorder, configs["default"])

    lanes_info = {
        "default": {"cuda_visible_devices": 0, "device_name": info["gpus"][0]},
        "bart_base": {"cuda_visible_devices": 1, "device_name": info["gpus"][1]},
        "bart_large": {"cuda_visible_devices": 1, "device_name": info["gpus"][1]},
    }
    _write_json(RESULTS / "gpu" / "devices.json", lanes_info)

    def lane_t5():
        train_and_evaluate(
            recorder, "default", configs["default"], outputs["default"], 0, deadline, eval_batch=8
        )

    def lane_bart():
        train_and_evaluate(
            recorder,
            "bart_base",
            configs["bart_base"],
            outputs["bart_base"],
            1,
            deadline,
            eval_batch=32,
        )
        hours_left = (deadline - time.time()) / 3600
        if "bart_large" in args.skip or hours_left < args.bart_large_min_hours:
            log(f"bart_large not started ({hours_left:.1f} h left)")
            return
        train_and_evaluate(
            recorder,
            "bart_large",
            configs["bart_large"],
            outputs["bart_large"],
            1,
            deadline,
            eval_batch=8,
        )

    lanes = []
    if "default" not in args.skip:
        lanes.append(threading.Thread(target=lane_t5))
    if "bart_base" not in args.skip:
        lanes.append(threading.Thread(target=lane_bart))
    for lane in lanes:
        lane.start()
    for lane in lanes:
        lane.join()
    # Only the trainable weights are kept: drop the final-epoch copies, keep best.pt and any
    # resume.pt of an unfinished run.
    for path in OUTPUTS.rglob("last.pt"):
        path.unlink()
    log("done")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("prep", "gpu"))
    parser.add_argument("--hours", type=float, default=7.0, help="time budget of the gpu stage")
    parser.add_argument("--bart-large-min-hours", type=float, default=3.0)
    parser.add_argument("--skip", nargs="*", default=[], help="configurations not to run")
    parser.add_argument("--resume-from", help="folder with the working files of an earlier run")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    {"prep": stage_prep, "gpu": stage_gpu}[args.stage](args)


if __name__ == "__main__":
    main()
