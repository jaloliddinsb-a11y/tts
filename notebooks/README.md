# Notebooks

Thin Google Colab notebooks: setup, configuration, and orchestration
only — all logic lives in the packages and is tested there. Every
recipe is resumable (`--resume auto`) and runs unchanged on rented
GPUs. Outputs are stripped with nbstripout; never commit outputs,
tokens, or personal Drive paths.

| Notebook | Status | Purpose |
|---|---|---|
| `00_setup.ipynb` | available | install packages, check GPU, mount Drive |
| `01_data_prep.ipynb` | planned (Phase 1) | VAD, ASR re-transcription, alignment, filters, shards |
| `02_train_vocoder.ipynb` | planned (Phase 1) | Vocos-style vocoder training |
| `03_train_flow.ipynb` | planned (Phase 1) | multivoice-flow training |
| `04_distill_flow.ipynb` | planned (Phase 1) | few-step distillation (4–8 NFE) |
| `05_finetune_lm.ipynb` | planned (Phase 2) | multivoice-lm fine-tuning |
| `06_eval.ipynb` | planned (Phase 1) | evaluation suite and golden test set |
| `07_export_onnx.ipynb` | planned (Phase 1) | ONNX/TensorRT export |

See `docs/how-to/train-on-colab.md` for the full workflow, compute
budgets, and checkpoint/resume conventions.
