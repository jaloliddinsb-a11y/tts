"""CLI: python -m multivoice_text [--explain] [--language tg] TEXT."""

import argparse
import sys

from multivoice_text.pipeline import Frontend


def main(argv: list[str] | None = None) -> int:
    """Run the frontend on the given text and write the result to stdout."""
    parser = argparse.ArgumentParser(prog="multivoice_text", description=__doc__)
    parser.add_argument("text", help="input text")
    parser.add_argument("--language", default="tg", help="BCP 47 language tag")
    parser.add_argument("--explain", action="store_true", help="print a per-token trace")
    args = parser.parse_args(argv)
    frontend = Frontend(args.language)
    output = frontend.explain(args.text) if args.explain else frontend.process(args.text).text
    sys.stdout.write(output + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
