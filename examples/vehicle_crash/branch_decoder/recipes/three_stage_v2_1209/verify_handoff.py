# SPDX-License-Identifier: Apache-2.0
"""Verify vehicle inputs and the Stage 1 → latent statistics → Stage 2 → Stage 3 chain."""

import argparse
import hashlib
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import torch

STAGES = {"spatial": (1, 150), "trajectory": (2, 900), "joint": (3, 200)}
PEAK_LR = {
    "spatial": 0.0001,
    "trajectory": 0.00015000000000000001,
    "joint": 7.500000000000001e-05,
}
MESH_SHA = "0517d26faeb81fc684fd23e3b4870b0d9ee932c8fcba4cd833851143c4b501c1"
LABELS_SHA = "c855ce7986be0d56cc97db72c7d7e9729b5ccc9983540860446e1c5d7ec0b600"
HYBRID = "hybrid_std_u1_rms_smooth_u23"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def check_inputs(vehicle, manifest, workers, local_workers=None):
    local_workers = workers if local_workers is None else local_workers
    require(
        1 <= local_workers <= workers, "Expected 1 <= local workers <= global workers"
    )
    visible_gpus = torch.cuda.device_count()
    require(
        torch.cuda.is_available() and visible_gpus >= local_workers,
        f"Requested {local_workers} ranks on this node, found {visible_gpus} visible CUDA devices",
    )
    splits = manifest["splits"]
    ids = manifest["case_ids"]
    require(
        {k: len(v) for k, v in splits.items()} == {"train": 92, "val": 12, "test": 12}
        and len(ids) == len(set(ids))
        and sorted(case for group in splits.values() for case in group) == sorted(ids),
        "Incorrect Toyota split",
    )
    data = (vehicle / manifest["dataset_dir"]).resolve()
    required = [data / "cases" / f"{case}.h5" for case in ids]
    required.extend(
        data / name for name in set(manifest["dataset_files"]) | {"element_activity.h5"}
    )
    missing = [
        str(path) for path in required if not path.is_file() or not path.stat().st_size
    ]
    require(not missing, f"Missing Toyota files: {missing}")
    return {
        "visible_gpus": visible_gpus,
        "requested_workers": workers,
        "requested_local_workers": local_workers,
        "dataset": str(data),
        "data_files": len(required),
    }


def check_stats(out, manifest, signature):
    path = out / "latent_statistics.pt"
    spatial = out / "spatial/best.pt"
    stats = checkpoint(path)
    parent = checkpoint(spatial)
    parent_sha = sha(spatial)
    require(
        parent["stage"] == 1
        and parent["manifest_signature"] == signature
        and stats["spatial_checkpoint_sha256"] == parent_sha,
        "Latent statistics belong to another spatial checkpoint",
    )
    cases = stats["train_cases"]
    require(
        len(cases) == len(set(cases)) == 24
        and set(cases) <= set(manifest["splits"]["train"]),
        "Latent fit must use 24 distinct training cases",
    )
    width = parent["config"]["effective_latent_dim"]
    require(width == 256, "Wrong detail width")
    mean, var = stats["mean"], stats["var"]
    require(
        stats["rows"] > 0
        and mean.shape == var.shape == (width,)
        and torch.isfinite(mean).all()
        and torch.isfinite(var).all()
        and (var >= 0).all(),
        "Invalid latent statistics",
    )
    return {
        "latent_statistics_sha256": sha(path),
        "spatial_best_sha256": parent_sha,
        "latent_dim": width,
        "rows": int(stats["rows"]),
        "train_cases": cases,
    }


def check_stage(phase, out, manifest_path, manifest, signature, workers):
    stage, epochs = STAGES[phase]
    dest = out / phase
    cfg, done = read(dest / "config.json"), read(dest / "completion.json")
    best = checkpoint(dest / "best.pt")
    require(
        done["status"] == "complete"
        and done["stage"] == best["stage"] == cfg["stage"] == stage
        and done["epochs"] == cfg["epochs"] == epochs
        and done["ddp_world_size"] == best["ddp_world_size"] == workers,
        f"Wrong {phase} completion, stage, epoch budget or rank count",
    )
    require(
        done["test_set_used"] is False
        and best["test_set_used"] is False
        and done["best_epoch"] == best["best_epoch"] == best["epoch"]
        and 1 <= best["epoch"] <= epochs
        and math.isfinite(done["best_score"])
        and done["best_score"] == best["best_score"],
        "Invalid best checkpoint",
    )
    # Resuming rewrites config.json but an earlier epoch can remain the best.
    # The trainer excludes these path fields when it validates a resume; its
    # source/asset signatures and all optimization parameters remain comparable.
    paths = {
        "manifest",
        "output",
        "resume",
        "initial_checkpoint",
        "wheel_groups",
        "circular_assembly_groups",
        "val_patch_ids_file",
        "seam_edges",
        "contact_pairs",
    }
    comparable = {k: v for k, v in cfg.items() if k not in paths}
    saved_config = {k: v for k, v in best["config"].items() if k not in paths}
    require(
        Path(cfg["manifest"]).resolve() == manifest_path
        and best["manifest_signature"] == signature
        and comparable == saved_config,
        "Checkpoint, config and current manifest do not agree",
    )
    best_sha = sha(dest / "best.pt")
    deformation_weight = 0.0001 if stage == 1 else 0.01
    if stage == 1 and cfg["deformation_weight"] == 0.01:
        # A completed spatial run can supply latent statistics after a recipe update.
        receipt_path = out / "verification" / "handoff_spatial.json"
        receipt = read(receipt_path) if receipt_path.is_file() else {}
        if (
            receipt.get("phase") == phase
            and receipt.get("manifest_signature") == signature
            and receipt.get("best_sha256") == best_sha
        ):
            deformation_weight = 0.01
    require(
        (
            cfg["deformation_weight"],
            cfg["deformation_rate_weight"],
            cfg["spatial_gradient_weight"],
            cfg["rate_scale_mm_s"],
        )
        == (deformation_weight, 0.01, 0.005, 10000.0),
        f"Unexpected {phase} physics supervision weights or velocity scale",
    )
    loss = cfg["node_loss"]
    require(
        loss["node_loss"] == HYBRID
        and loss["channel_objectives"] == ["std_mse", "rms_smooth_l1", "rms_smooth_l1"]
        and loss["smooth_l1_beta"] == 0.5,
        "Incorrect displacement objective",
    )
    catalog_digest = manifest.get("circular_assembly_groups_sha256") or manifest.get(
        "wheel_groups_sha256"
    )
    require(
        catalog_digest
        and cfg.get("circular_assembly_groups_sha256", cfg.get("wheel_groups_sha256"))
        == catalog_digest,
        "Circular assembly catalog differs from the partition manifest",
    )
    panel = "joint_validation_patches.json" if stage == 3 else "validation_patches.json"
    require(
        cfg["val_patch_ids"] == read(manifest_path.parent / "assets" / panel),
        "Wrong validation region IDs",
    )
    result = {
        "stage": stage,
        "epochs": epochs,
        "best_epoch": best["epoch"],
        "best_score": done["best_score"],
        "best_sha256": best_sha,
        "node_loss": loss["node_loss"],
        "ddp_world_size": workers,
    }
    require(
        cfg["region_balance_power"] == 0.5
        and cfg["group_floor_fraction"] == 0.25
        and cfg["effective_latent_dim"] == 256
        and cfg["specialist_count"] == 36
        and best["specialist_spec"]["format"] == "vehicle_part_specialists_v2",
        "Incompatible part balancing or model shape",
    )
    report = best["validation"]
    require(
        report["split"] == "val"
        and report["test_set_used"] is False
        and math.isfinite(report["selection_score"])
        and report["selection_score"] == best["best_score"],
        "Best score differs from the stored validation selection score",
    )
    require(
        cfg["steps_per_epoch"] == (128 if stage == 1 else 256)
        and cfg["seed"] == 42
        and math.isclose(cfg["learning_rate"], PEAK_LR[phase], rel_tol=1e-12)
        and cfg["min_learning_rate"] == 1e-6,
        "Effective training schedule differs from the planned trial",
    )
    result["best_validation_selection_score"] = report["selection_score"]
    result["peak_learning_rate"] = cfg["learning_rate"]
    if stage == 1:
        require(
            best["parent_checkpoint"]
            == dict(
                stage=1,
                epoch=69,
                sha256="1683718d7ea90f01d44629378c6241b1907c67192c4150f9a08ab2352444c0ec",
            )
            and cfg["dynamics_field_weight"] == 0.1
            and math.isclose(
                report["global_selection_score"],
                (
                    report["reconstruction_selection_score"]
                    + report["one_step_selection_score"]
                )
                / 2,
            ),
            "Spatial checkpoint has an unexpected parent",
        )
        return result
    previous = out / ("spatial" if stage == 2 else "trajectory") / "best.pt"
    receipt = read(dest / "parent_checkpoint.json")
    previous_best = checkpoint(previous)
    # A resumed run records --resume and leaves --initial-checkpoint unset.
    # Both paths through the trainer preserve the immutable parent receipt.
    if cfg.get("resume"):
        require(
            Path(cfg["resume"]).resolve().parent == dest.resolve(),
            "Resume checkpoint belongs to another stage",
        )
    else:
        require(
            cfg.get("initial_checkpoint")
            and Path(cfg["initial_checkpoint"]).resolve() == previous.resolve(),
            "Wrong initial checkpoint path",
        )
    require(
        receipt == best["parent_checkpoint"]
        and receipt["sha256"] == sha(previous)
        and receipt["stage"] == previous_best["stage"] == stage - 1
        and receipt["epoch"] == previous_best["epoch"]
        and receipt["source_signature"] == previous_best["source_signature"]
        and previous_best["manifest_signature"] == signature,
        "Wrong parent checkpoint",
    )
    require(
        Path(cfg["latent_stats"]).resolve() == (out / "latent_statistics.pt").resolve()
        and cfg["latent_var_normalize"]
        and cfg["seam_edges_sha256"] == manifest["seam_edges_sha256"],
        "Wrong latent statistics or seam topology",
    )
    result["parent"] = receipt
    result["statistics"] = check_stats(out, manifest, signature)
    require(
        result["statistics"]
        == read(out / "verification/handoff_statistics.json")["statistics"],
        "Latent statistics file changed after fitting",
    )
    backend = best["dynamics_kwargs"].get("scan_backend", "parallel")
    expected_backend = (
        cfg.get("scan_backend", "parallel")
        if stage == 2
        else previous_best["dynamics_kwargs"].get("scan_backend", "parallel")
    )
    require(
        backend == expected_backend == "mamba",
        "Temporal checkpoint scan backend differs from its Stage 2 configuration",
    )
    result["scan_backend"] = backend
    if stage == 3:
        require(
            cfg["unfreeze"] == "all"
            and cfg["dynamics_correction"]
            and best["correction_state"]
            and cfg["contact_pairs_sha256"] == manifest["contact_pairs_sha256"],
            "Stage 3 correction or contact topology missing",
        )
    return result


def verify(vehicle, out, phase, workers, local_workers=None):
    path = (vehicle / "manifest.json").resolve()
    out = out.resolve()
    manifest = read(path)
    signature = hashlib.sha256(
        json.dumps(manifest, sort_keys=True).encode()
    ).hexdigest()
    require(
        manifest["patches"] == 5055
        and manifest["partition"]["physical_regions"] == 5009
        and manifest["partition"]["physical_node_region_int32_sha256"] == LABELS_SHA
        and manifest["mesh_sha256"] == MESH_SHA,
        "Expected the 5,055-region whole-part mesh",
    )
    if phase == "inputs":
        details = check_inputs(path.parent, manifest, workers, local_workers)
    elif phase == "statistics":
        details = {"statistics": check_stats(out, manifest, signature)}
    else:
        details = check_stage(phase, out, path, manifest, signature, workers)
    return {
        "phase": phase,
        "manifest_signature": signature,
        "mesh_sha256": MESH_SHA,
        "checked_utc": datetime.now(UTC).isoformat(),
        **details,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vehicle_partition", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("phase", choices=["inputs", "statistics", *STAGES])
    parser.add_argument(
        "--workers", type=int, default=8, help="Global training rank count"
    )
    parser.add_argument(
        "--local-workers",
        type=int,
        help="Ranks on this node for the input check (default: --workers)",
    )
    args = parser.parse_args()
    report = verify(
        args.vehicle_partition,
        args.output_dir,
        args.phase,
        args.workers,
        args.local_workers,
    )
    target = args.output_dir / "verification" / f"handoff_{args.phase}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    tmp.replace(target)
    print(json.dumps(report, allow_nan=False), flush=True)
