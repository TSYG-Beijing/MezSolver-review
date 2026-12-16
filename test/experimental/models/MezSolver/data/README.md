# PartAutoencoder v1 CPU reference

`part_autoencoder_v1.pth` records outputs from the frozen implementation
before `PartAutoencoder` adopted the explicit spatial constructor. The
reference build combined the PhysicsNeMo base revision
`f894513090064ca1181f074c5e7a4ce454de4a14` with the experimental
model sources at that point. The upstream base alone does not contain
this model.

The file stores the SHA-256 of every Python file in the frozen model package
under `source_sha256`. The reference `part_decoder.py` hash is
`cf12732b7fc7eb6269d3b8cbf3bc73513567e4748cdc91c07fe2d5456340244b`.
The distributed fixture's SHA-256 is
`3bf7f800dc7693d2bc415737d84700a87025c09169f3cd8aba31696f1edac8a9`.

## Inputs and checks

The synthetic strip contains 20 nodes in three patches, 28 local rows
including halos, and 72 directed edges. Its two sides use independent
decoder heads. Output rows interleave the patches and heads. The input
includes missing observations, categorical memberships and two large
patches with four detail slots each.

Both configurations use CPU seed 2311. The test assigns random weights
in multiples of 1/256, with the shared parameters initialized first.
This activates the detail projection and distinguishes the two heads.
The fixture contains synthetic inputs and expected outputs only.
No training data or learned weights are required.

The reference was generated with PyTorch 2.14.0+cpu in float32 using one
thread and the highest matmul precision. The test compares all forward
fields, node encodings, decoder projections and queries, a single decode,
three decoded frames and the detail routing output. The reference decodes
one frame per chunk. The test also reuses a cached decoder context across
chunks of two frames. The tolerances are `rtol=2e-5` and `atol=2e-6`.

## Run the regression test

From the repository root, compare the current model with the frozen outputs.

```bash
python -m pytest -q test/experimental/models/MezSolver/test_part_regression.py
```

The regression test reads the stored fixture and never regenerates it.
The [v3 source snapshot](https://github.com/TSYG-Beijing/MezSolver-review/tree/MezSolver_carcrash_test-v3/test/experimental/models/MezSolver)
preserves the original generator for provenance. A different PyTorch build
can serialize identical tensors to different bytes. Review tensor differences
before adopting a new fixture version.
