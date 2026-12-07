import argparse
import copy
import random
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import torch
import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path)
    parser.add_argument(
        "--sessions",
        type=int,
        nargs="+",
        choices=[4, 8],
        default=[4, 8],
    )
    args = parser.parse_args()

    repo = Path(__file__).resolve().parent

    # Automatically find the data folder.
    if args.data_root:
        data_root = args.data_root.expanduser().resolve()
    else:
        data_root = repo / "data"
        if (data_root / "89335547").is_dir():
            data_root = data_root / "89335547"

    assert (repo / "emg2qwerty/train.py").is_file(), (
        "Put this script in the main emg2qwerty folder."
    )
    assert (repo / "config/model/mamba_bi.yaml").is_file(), (
        "Missing config/model/mamba_bi.yaml"
    )
    assert torch.cuda.is_available(), (
        "This Mamba implementation requires a CUDA GPU."
    )

    # Read the original full-data split.
    config_dir = repo / "config/user"
    original = yaml.safe_load(
        (config_dir / "single_user.yaml").read_text()
    )

    train_sessions = copy.deepcopy(original["dataset"]["train"])

    assert len(train_sessions) == 16, (
        "Expected 16 training sessions in single_user.yaml."
    )

    # Same subset selection used for CNN+LSTM.
    random.Random(1501).shuffle(train_sessions)

    # Create both subset configuration files.
    for count in [4, 8]:
        config = copy.deepcopy(original)
        config["dataset"]["train"] = train_sessions[:count]

        # Check that every required recording exists.
        for split in ["train", "val", "test"]:
            for recording in config["dataset"][split]:
                path = data_root / (
                    recording["session"] + ".hdf5"
                )
                if not path.is_file():
                    raise FileNotFoundError(
                        f"Missing recording: {path}"
                    )

        destination = (
            config_dir / f"single_user_{count}.yaml"
        )

        # Preserve existing matching splits.
        if destination.exists():
            existing = yaml.safe_load(
                destination.read_text()
            )
            if existing["dataset"] != config["dataset"]:
                raise ValueError(
                    f"{destination} contains a different split. "
                    "Use identical subsets for CNN+LSTM and Mamba."
                )
        else:
            destination.write_text(
                "# @package _global_\n"
                + yaml.safe_dump(config, sort_keys=False)
            )

        print(
            f"Ready: {destination.name} "
            f"with {count} training sessions",
            flush=True,
        )

    # Run each requested experiment sequentially.
    for count in args.sessions:
        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )
        run_dir = (
            repo
            / "logs"
            / f"efficiency_mamba_{count}_{timestamp}"
        )
        run_dir.mkdir(parents=True)

        command = [
            sys.executable,
            "-u",
            "-m",
            "emg2qwerty.train",
            "model=mamba_bi",
            f"user=single_user_{count}",
            f"dataset.root={data_root}",
            "transforms=log_spectrogram",
            "decoder=ctc_greedy",
            "checkpoint=null",
            "train=True",
            "seed=1501",
            "batch_size=32",
            "num_workers=1",
            "trainer.accelerator=gpu",
            "trainer.devices=1",
            "trainer.max_epochs=40",
            "+trainer.num_sanity_val_steps=0",
            "+trainer.gradient_clip_val=1.0",
            f"hydra.run.dir={run_dir}",
        ]

        print(
            f"\nStarting {count}-session experiment",
            flush=True,
        )
        print(f"Run folder: {run_dir}", flush=True)

        # Print output and save it to console.txt.
        with (run_dir / "console.txt").open("w") as log:
            with subprocess.Popen(
                command,
                cwd=repo,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            ) as process:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()

                return_code = process.wait()

        if return_code != 0:
            raise SystemExit(
                f"Training failed. Check "
                f"{run_dir / 'console.txt'}"
            )

        print(
            f"\nFinished {count}-session experiment.",
            flush=True,
        )


if __name__ == "__main__":
    main()