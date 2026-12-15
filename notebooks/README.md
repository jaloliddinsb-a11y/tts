# Notebooks

Thin Google Colab notebooks: setup, configuration, and orchestration
only — all logic lives in the packages and is tested there. Every
recipe is resumable (`--resume auto`) and runs unchanged on rented
GPUs. Outputs are stripped with nbstripout; never commit outputs,
tokens, or personal Drive paths.

| Notebook | Status | Purpose |
|---|---|---|
| `00_setup.ipynb` | available | install packages, check GPU, mount Drive |
| `01_prepare_data.ipynb` | available (skeleton) | pack prepared audio+text pairs into WebDataset shards |
| `02_train_flow.ipynb` | available (skeleton) | resumable multivoice-flow training (`tiny` smoke preset) |
| `03_evaluate_and_export.ipynb` | available (skeleton) | sample mels, debug audio, export safetensors |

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
