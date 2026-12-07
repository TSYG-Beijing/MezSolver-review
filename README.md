# MezSolver contribution review

MezSolver learns three displacement components on a fixed finite-element mesh. The spatial model reconstructs a field and predicts one step ahead. The temporal model forecasts a trajectory from the initial observation and known conditions. Joint training can refine both models and the mesh-edge correction network.

| Location | Contents |
| --- | --- |
| [main/physicsnemo](main/physicsnemo/experimental/models/partitioned_mesh) | Reusable PhysicsNeMo model implementations |
| [main/training](main/training/README.md) | Three training entry points, mesh and time-series objectives, evaluation, export, synthetic data and tests |
| [examples/vehicle_crash](examples/vehicle_crash/README.md) | Toyota collision training recipe and the 5,055-region whole-part mesh partition |

## Install the models

From the review repository root, use a Linux environment with a PyTorch build suited to your CPU or GPU. Install the model sources in a dedicated PhysicsNeMo checkout at the reviewed base revision.

```bash
git clone https://github.com/NVIDIA/physicsnemo.git ../physicsnemo-mezsolver
git -C ../physicsnemo-mezsolver checkout f32f11b3c63b683af3b2af1afce49a105019974c
cp -R main/physicsnemo/experimental/models/partitioned_mesh ../physicsnemo-mezsolver/physicsnemo/experimental/models/
python -m pip install -e ../physicsnemo-mezsolver
python -m pip install -r main/training/requirements.txt
python -c "from physicsnemo.experimental.models.partitioned_mesh import PartitionAutoencoder"
```

The [CPU example](main/training/README.md#run-all-three-stages-on-cpu) creates its own analytic data. The [vehicle example](examples/vehicle_crash/README.md) includes the spatial partition and requires the matching simulation responses. Run the training tests from the repository root with `python -m pytest -q main/training/tests`.

## Earlier review snapshot

The original [source archive](MezSolver_public.zip), [upstream patch](partitioned-mesh-displacement.patch), [file manifest](manifest.json), [source tree](changes) and [maintainer note](MezSolver_Maintainer_Review.docx) record the earlier submission against the same PhysicsNeMo revision. Its installation instructions are in [APPLY.md](APPLY.md). The current three-stage implementation and vehicle example are in the directories listed above.

See [LICENSE.txt](LICENSE.txt) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for source licensing and attribution.
