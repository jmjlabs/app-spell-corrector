from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .engine import SpellCorrector


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spell-corrector",
        description="Bayesian & SymSpell Damerau-Levenshtein spell correction engine.",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=None,
        help="Optional custom plaintext training corpus file",
    )

    sub = parser.add_subparsers(dest="command")

    sug = sub.add_parser("suggest", help="Rank top-k corrections for a single word")
    sug.add_argument("word", type=str, help="Query word to inspect")
    sug.add_argument("-k", "--top-k", type=int, default=5, help="Max suggestions")
    sug.add_argument("--prev", type=str, default=None, help="Preceding context word")
    sug.add_argument("--json", action="store_true", help="Output structured JSON")

    fix = sub.add_parser("fix", help="Correct prose string or file")
    fix.add_argument("text", nargs="?", default=None, help="Inline text or stdin")
    fix.add_argument("-i", "--input", type=Path, default=None, help="Input text file")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    engine = SpellCorrector(use_default_corpus=True)
    if args.corpus is not None:
        if not args.corpus.is_file():
            print(f"Error: corpus file not found: {args.corpus}", file=sys.stderr)
            return 2
        engine.train_from_file(args.corpus)

    if args.command == "suggest":
        res = engine.correct_word(args.word, prev_word=args.prev, top_k=args.top_k)
        if args.json:
            payload = {
                "original": res.original,
                "corrected": res.corrected,
                "changed": res.changed,
                "edit_distance": res.edit_distance,
                "candidates": [
                    {
                        "word": c.word,
                        "edit_distance": c.edit_distance,
                        "frequency": c.frequency,
                        "log_score": c.log_score,
                    }
                    for c in res.candidates
                ],
            }
            print(json.dumps(payload, indent=2))
        else:
            for c in res.candidates:
                print(
                    f"{c.word}\tdist={c.edit_distance}"
                    f"\tfreq={c.frequency}\tlogP={c.log_score}"
                )
        return 0

    if args.command == "fix":
        if args.input is not None:
            raw = args.input.read_text(encoding="utf-8")
        elif args.text is not None:
            raw = args.text
        else:
            raw = sys.stdin.read()
        print(engine.correct_text(raw))
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
