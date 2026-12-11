# SPDX-License-Identifier: Apache-2.0
"""Execute the actual launch plan with short budgets on one or more GPUs and a fresh scratch path."""

import os
import shlex
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
out = Path(sys.argv[1]).resolve()
out.mkdir(exist_ok=False)
env = dict(
    os.environ,
    TUNING_PLAN="1",
    OUTPUT_DIR=str(out),
    MASTER_ADDR="127.0.0.1",
    MASTER_PORT="29742",
    NNODES="2",
    GPUS="8",
    NODE_RANK="0",
)
plan = subprocess.check_output(
    ["bash", str(root / "train_vehicle.sh"), "all"], env=env, text=True
)
for line in plan.splitlines():
    tokens = shlex.split(line)
    entries = [
        i
        for i, t in enumerate(tokens)
        if Path(t).name
        in (
            "train_stage_1.py",
            "train_stage_2.py",
            "train_stage_3.py",
            "fit_latent_statistics.py",
        )
    ]
    if not entries:
        continue
    cmd = [sys.executable] + tokens[entries[0] :]
    if "fit_latent_statistics.py" in cmd[1]:
        cmd += ["--cases", "2", "--patches", "160", "--frames", "3"]
    else:
        cmd += [
            "--epochs",
            "1",
            "--steps-per-epoch",
            "2",
            "--warmup-epochs",
            "0",
            "--val-max-cases",
            "1",
            "--val-max-frames",
            "2",
            "--response-cache-mb",
            "512",
            "--validation-cache-mb",
            "512",
        ]
    print("Testing", cmd[1], flush=True)
    ranks = int(os.environ.get("SMOKE_RANKS", "1"))
    if ranks > 1 and "fit_latent_statistics.py" not in cmd[1]:
        cmd[1:1] = ["-m","torch.distributed.run","--standalone",f"--nproc-per-node={ranks}"]
    subprocess.run(cmd, check=True)
print("THREE STAGES PASSED", flush=True)
