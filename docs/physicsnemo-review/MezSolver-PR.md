# Multiscale Evolution of Regional Latents in Z-Space for Stable Long-Horizon Physical Prediction

## Description

Closes #{{ISSUE}}

This PR adds **MezSolver** to `physicsnemo.experimental.models.MezSolver` and a Toyota Yaris frontal impact example to `examples/vehicle_crash`. The model predicts a displacement trajectory on a fixed finite element mesh. The example takes the initial displacement field and impact speed and returns three components at 1,488,757 nodes every 5 ms through 150 ms.

### Model and training

Each node has one core region and may appear in neighboring halos. Message passing uses core and halo nodes. Multiscale attention pools only core nodes. During spatial training, an auxiliary one-step predictor uses two consecutive latent states and the time increments to predict the next state. Its loss compares the prediction with a detached latent target and compares decoded displacements with the reference field.

At inference, `TemporalPredictor` evolves the initial regional states in Z-space. Causal selective state-space blocks use the physical time increments. The vehicle configuration exchanges information along the region graph after the first block. A coordinate-conditioned decoder recovers displacements at selected nodes. The example maps 918 part labels to 36 decoder heads.

`PartitionAutoencoder` and `TemporalPredictor` inherit from `physicsnemo.core.Module` and reuse PhysicsNeMo's `FCLayer`, `Mlp` and `FourierPositionalEmbedding`. The public API checks tensor shapes, device placement and decoder cache structure. Tests cover nonuniform time steps, halo ownership, node order, legacy weights, fixed outputs and checkpoint round trips.

| Area | Entry point |
| --- | --- |
| Encode, evolve and decode | `docs/api/models/MezSolver.rst` |
| Mesh partitioning and static topology | `physicsnemo/experimental/models/MezSolver/preprocessing/` |
| Sample forecast and data requirements | `examples/vehicle_crash/README.md` |
| Training from random initialization | `examples/vehicle_crash/training/run_all.py` |
| Versioned assets and score verification | `examples/vehicle_crash/inference/verify_release.py` |

The three stages have separate Python entry points and YAML configurations. Stage 1 trains the spatial autoencoder for 120 epochs of 32 updates. Stage 2 freezes the selected encoder, caches regional states and trains the temporal predictor for 10,000 updates. Stage 3 fits three residual branches, jointly fine-tunes the decoders for up to six epochs and trains a geometry corrector for 20 epochs. Validation determines which ensemble and corrections to retain.

The launcher accepts a GPU count. By default, stages 1 and 2 use a global batch size of `max(8, number of GPUs)`. Two workers accumulate four microsteps. Stage 3 distributes eight logical shards per branch and assigns frames to workers. Different worker counts can change the optimization trajectory. New training snapshots record the partition manifest digest and check it before resuming or advancing to later stages.

### Results from the v4 training run

The split contains 92 training, 12 validation and 12 test trajectories. Starting from random weights, the [training revision](https://github.com/TSYG-Beijing/MezSolver-review/commit/08b4db30553e503a8c8c2db022bad7ac87ad1b9b) completed all three stages, export and validation in **1 h 56 min 38 s** on eight H100 80 GB GPUs using BF16. The run reused the partition and topology. Timing excludes host preflight and data preparation. The highest sampled memory use on any GPU was 34.58 GB, including other device allocations.

The [v4 release](https://github.com/TSYG-Beijing/MezSolver-review/releases/tag/MezSolver_carcrash_test-v4) is the default for downloads and inference. It pairs the selected checkpoints with their frozen runtime. The same ensemble was evaluated on both splits, with only frame zero supplied to the predictor. Each split contains 360 forecast frames.

| Split | Magnitude RMSE (mm) | Mean relative L2, magnitude | Position RMSE (mm) | Mean relative L2, position | Position RMSE at 150 ms (mm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation | 2.7948 | 0.4820% | 4.2101 | 0.1644% | 6.8678 |
| Test | 2.6121 | 0.4661% | 3.9380 | 0.1532% | 6.3063 |

Magnitude RMSE compares displacement norms. Position RMSE uses the Euclidean distance between predicted and reference positions. Both pool valid node–frame pairs, excluding stationary barrier nodes and time zero. Relative L2 errors are averaged over frames. The position denominator includes the reference coordinates.

The test speeds range from 40.2 to 59.8 km/h. Each is within 0.2 km/h of a training speed. The test set was consulted during development. These results measure speed interpolation on one mesh over 150 ms. They do not establish generalization to other geometries, load cases or longer horizons. The [reproduction report](https://github.com/TSYG-Beijing/MezSolver-review/blob/58e86bba7cb362e31d5f0f6393c90a89181bb157/docs/benchmarks/yaris-1214/reproduction-v4.md) gives per-split metrics and training details.

### How to verify

[Contribution branch](https://github.com/TSYG-Beijing/physicsnemo/tree/feature/mezsolver) · [Code changes from `f89451309006` to `fd67d5b818e7`](https://github.com/TSYG-Beijing/physicsnemo/compare/f894513090064ca1181f074c5e7a4ce454de4a14...fd67d5b818e70e10f8b7d730bacfdb6f9a0cdd41) · [CPU and H100 verification](https://github.com/TSYG-Beijing/MezSolver-review/blob/58e86bba7cb362e31d5f0f6393c90a89181bb157/docs/benchmarks/yaris-1214/reproduction-v4.md#deterministic-cuda-inference)

Run these commands from the repository root. They require no vehicle histories or trained weights.

```bash
V=examples/vehicle_crash
uv sync --frozen --group dev
uv pip install -r "$V/requirements.txt"
uv run --no-sync python -m pytest -q test/experimental/models/MezSolver "$V"
uv run --no-sync python "$V/training/run_all.py" check
uv run --no-sync python "$V/training/run_all.py" --dry-run --num-gpus 2
uv run --no-sync python "$V/inference/verify_release.py" --benchmark "$V/reference/metrics"
```

The last command recomputes seven metrics per split from 720 archived frame records. Repeating the full finite element evaluation requires the external histories. To run the public validation sample, choose an unused output path.

```bash
I=examples/vehicle_crash/inference
B=MezSolver-v4
uv run --no-sync python "$I/download_assets.py" --output "$B"
uv run --no-sync python "$I/verify_release.py" --bundle "$B" --model "$B/model"
uv run --no-sync python "$I/inference.py" --bundle "$B" --device cpu --out forecast.npz
```

### Check repeatability and agreement across devices

For the optional Linux CUDA path, install the compatible Mamba extension as described in the example README. Run these commands in the environment that contains the extension. The runner sets the cuBLAS workspace before initializing CUDA, fixes the PyTorch seed, disables cuDNN benchmarking and requests deterministic algorithms in the child process.

```bash
python "$I/inference.py" --bundle "$B" --device cuda --deterministic --out a.npz
python "$I/inference.py" --bundle "$B" --device cuda --deterministic --out b.npz
python "$I/verify_release.py" --prediction a.npz --prediction-device cuda-deterministic
python "$I/verify_release.py" --comparison-mode numerical \
    --reference-prediction a.npz --prediction b.npz --max-rmse-mm 0 --max-node-error-mm 0
python "$I/verify_release.py" --comparison-mode numerical \
    --reference-prediction forecast.npz --prediction a.npz
```

Exact mode verifies five array digests against a specific runtime profile. The historical CPU and CUDA digests are preserved. Bitwise reproducibility depends on the hardware, software versions and third-party kernels. Numerical mode requires two distinct forecasts and validates their sample identity, solver ordering and time grid. The JSON report includes the RMS and maximum 3D distance between corresponding nodes and a pooled relative L2 ratio. A mismatch in either distance limit returns a nonzero exit status. The defaults of 0.005 mm and 0.5 mm are empirical regression limits for this public sample. These comparisons quantify differences between forecasts. The benchmark table measures error against the finite element solution.

### Verification performed

- **Windows CPU.** Of 584 targeted tests, 582 passed and two CUDA tests were skipped. All 130 subtests passed. Statement coverage of the model package was 95.91%. The four-thread run with the deterministic launcher reproduced the archived 46.7 km/h NPZ byte for byte.
- **Linux CUDA.** 584 targeted tests and 130 subtests passed on one H100 with PyTorch 2.13.0, CUDA 13.0 and Mamba 2.2.6.post3. Two deterministic runs in separate processes matched the pinned displacement digest. Loading the same checkpoints into the proposed model and tracing the native scan yielded 148 fused calls and identical values for all 133,988,130 displacement components. Relative to the four-thread CPU prediction, the CUDA run had a nodal RMSE of 0.002477 mm and a maximum nodal difference of 0.286175 mm.
- **Artifacts and packaging.** We verified 127 distribution files and 103 model files, checked the archived v3 sample and recomputed seven metrics per split from 720 stored frame records. Replaying the merge from 5,663 parent regions reproduced the 5,055-region assignment. The repository hooks, dependency lock check, wheel build and strict Sphinx build for the model page passed.
- **Earlier integration evidence.** The previous candidate reproduced all 720 validation and test frame digests with v4 weights. It also passed four- and eight-GPU NCCL and short distributed optimizer checks. The current revision adds range checks for temporal features, CSR offsets and partition weights, as well as launcher and verification changes. Its GPU verification covered one public trajectory and the targeted tests. The complete evaluation and distributed checks have not been repeated on this revision.

These results cover MezSolver and the vehicle example. The full upstream suite remains unverified. A prior broader Windows run encountered eight failures also present on the unmodified baseline and two cleanup errors that disappeared in isolated reruns.

## Checklist

- [ ] I am familiar with the [Contributing Guidelines](https://github.com/NVIDIA/physicsnemo/blob/main/CONTRIBUTING.md).
- [x] New or existing tests cover these changes.
- [x] The documentation is up to date with these changes.
- [x] The [CHANGELOG.md](https://github.com/NVIDIA/physicsnemo/blob/main/CHANGELOG.md) is up to date with these changes.
- [ ] An [issue](https://github.com/NVIDIA/physicsnemo/issues) is linked to this pull request.
- [ ] I have reviewed the [model implementation standards](https://github.com/NVIDIA/physicsnemo/blob/main/CODING_STANDARDS/MODELS_IMPLEMENTATION.md) and verified compliance.

## Dependencies

The default partitioner uses NumPy. The portable scan uses PyTorch. Two optional extras are declared in `pyproject.toml` and recorded in `uv.lock`.

- `mezsolver-metis` enables weighted graph cuts with `pymetis>=2025.2.2`.
- `mezsolver-mamba` enables the fused selective scan with `mamba-ssm>=2.2.6.post3,<3` on Linux with CUDA.

Full training requires Linux, CUDA, NCCL, the fused kernel, scratch space and externally supplied HDF5 histories, masks and element activity data. The public bundle includes a partition and both graph files. Rebuilding from the earlier base mesh requires engineering-adjusted labels in `regularized.npz`. Rebuilding the graph requires complete surface connectivity or face adjacency. Production checkpoints and simulation histories remain external.

## Review Process

The PhysicsNeMo team reviews all pull requests before merging. GitHub may assign a maintainer based on the files changed. Automated feedback can help identify issues. Maintainers make the final decision.
