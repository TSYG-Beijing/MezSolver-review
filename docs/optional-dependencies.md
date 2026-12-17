# Optional MezSolver dependencies

The default tree partitioner and the PyTorch `parallel` scan work without either
extension. Install the extension for the feature you use.

## Example installation

Start with PhysicsNeMo and the matching PyTorch build installed. From the review
repository root, enter the example directory and install its base requirements.

```bash
cd examples/vehicle_crash
python -m pip install -r requirements.txt
```

For `AdaptiveConfig(method="metis")`, install
[PyMetis](https://pypi.org/project/pymetis/2025.2.2/).

```bash
python -m pip install -r requirements-metis.txt
```

The [historical vehicle candidate](../examples/vehicle_crash/vehicle_partition/PARTITIONING.md#reproduce-the-earlier-response-weighted-candidate)
used PyMetis 2025.2.2. Pin `pymetis==2025.2.2` for that replay. The published
partition can be loaded without running METIS.

For the fused `mamba` scan, use Linux with CUDA-enabled PyTorch and a matching
CUDA toolkit. Build [Mamba](https://pypi.org/project/mamba-ssm/2.2.6.post3/)
against the installed PyTorch. Run the vehicle preflight on one GPU to check
the forward and backward passes and NCCL communication.

```bash
python -m pip install --no-build-isolation -r requirements-mamba.txt
python training/run_all.py preflight --num-gpus 1 --precision fp32
```

## PhysicsNeMo integration

The [metadata patch](physicsnemo-optional-dependencies.patch) targets PhysicsNeMo
`f894513`. It adds two independent extras to the upstream `pyproject.toml`.
Neither changes the core installation or the shared `model-extras` group.

| Extra | Package | Purpose |
| --- | --- | --- |
| `mezsolver-metis` | `pymetis>=2025.2.2` | Weighted mesh cuts |
| `mezsolver-mamba` | `mamba-ssm>=2.2.6.post3,<3` on Linux | Fused CUDA scan |

The [complete PhysicsNeMo fork at `fd67d5b818e7`](https://github.com/TSYG-Beijing/physicsnemo/tree/fd67d5b818e70e10f8b7d730bacfdb6f9a0cdd41)
already contains the extras and the matching `uv.lock`. Skip the patch for
that checkout. To reproduce the metadata changes on a clean upstream
`f894513` checkout, run the following from its root and set `review` to
the local review repository.

```bash
review=/absolute/path/to/MezSolver-review
patch="$review/docs/physicsnemo-optional-dependencies.patch"
git apply --check "$patch"
git apply "$patch"
uv lock
uv lock --check
git diff -- pyproject.toml uv.lock
```

The upstream metadata governs the package dependencies under `EXT-001` and
`EXT-002`. Keep the example requirements and runtime checks aligned with the
extras. Load each backend only when requested, following `EXT-003` through
`EXT-005` and `MOD-011`.
