# Notebooks

Thin Google Colab notebooks: setup, configuration, and orchestration
only — all logic lives in the packages and is tested there. Every
recipe is resumable (`--resume auto`) and runs unchanged on rented
GPUs. Outputs are stripped with nbstripout; never commit outputs,
tokens, or personal Drive paths.

| Notebook | Status | Purpose |
|---|---|---|
| `00_setup.ipynb` | available | install packages at one revision, check GPU, mount Drive |
| `01_prepare_data.ipynb` | available | run the `multivoice-data` pipeline and publish a verified shard snapshot (`index.json` plus listed archives) to Drive |
| `02_train_flow.ipynb` | available (skeleton) | cache the snapshot locally, resumable multivoice-flow training (`tiny` smoke preset) |
| `03_evaluate_and_export.ipynb` | available (skeleton) | EMA dev loss, sample mels, debug audio, export EMA safetensors |

## Pinning the revision

Every notebook starts with one parameter cell, `REPO_REF`, and installs
`multivoice-text`, `multivoice-audio`, `multivoice-data`, and
`multivoice-models[train]` from that same revision of the repository.
The default is `main`, which moves; for a reproducible run replace it
with a full commit SHA (or tag) in every notebook you run. The cell
after the install prints the commit that was actually installed and
fails if the packages differ.

## Data contract

Notebook 01 runs the `multivoice-data` pipeline; its `index.json` is the
commit point. Notebooks 02 and 03 copy only the index and the archives
it lists, verified against the recorded checksums, and training reads
shards through the index. Training uses the `train` split and
evaluation uses `dev`; `test` is never loaded.

The flow notebooks run the **training skeleton**: a compact
from-scratch model that verifies the recipe end to end on CPU/Colab.
The `tiny` preset is for smoke tests only and makes no quality claims.
Phase 1 releases adapt permissively licensed bases
([ADR 0010](../docs/adr/0010-adapt-permissive-bases.md)); that pilot,
the cleaning pipeline (`multivoice-data`), vocoder training, guidance
distillation, LM fine-tuning, the evaluation suite, and ONNX export are
planned (Phase 1–2).

See `docs/how-to/train-on-colab.md` for the full workflow, compute
budgets, and checkpoint/resume conventions.
