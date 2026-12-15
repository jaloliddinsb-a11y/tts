"""CLI entry point: ``python -m multivoice_models.training``.

Torch is imported only when a run actually starts, so ``--help`` and
config validation work without the ``train`` extra.
"""

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from multivoice_models.errors import ModelsError
from multivoice_models.training.config import load_train_config

logger = logging.getLogger(__name__)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the trainer from a TOML config.

    Args:
        argv: Command-line arguments; None reads ``sys.argv``.

    Returns:
        0 on success, 2 on a configuration or checkpoint error.
    """
    parser = argparse.ArgumentParser(
        prog="python -m multivoice_models.training",
        description="Train the multivoice-flow skeleton (resumable, safetensors checkpoints).",
    )
    parser.add_argument("--config", type=Path, required=True, help="TOML run configuration")
    parser.add_argument(
        "--resume",
        default=None,
        help="'auto' for the newest checkpoint in the config directory, or a step directory",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        config = load_train_config(args.config)
        from multivoice_models.training.trainer import Trainer

        trainer = Trainer(config)
        trainer.fit(resume=args.resume)
    except ModelsError as exc:
        logger.error("%s", exc)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
