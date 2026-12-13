"""The gpt2dissect command.

gpt2dissect ablation   run the ablation study on GPT-2 small
gpt2dissect syntax     run the syntax and semantics study on one or more model sizes
gpt2dissect figures    redraw the figures and summary tables from the saved results
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .model import MODELS


def _ablation(args: argparse.Namespace) -> None:
    from . import ablation_study
    from .model import load_lm, set_seed
    from .tasks import load_task_data

    set_seed(args.seed)
    lm = load_lm(args.model, args.device)
    print(f"{lm.name} on {lm.device}: {lm.n_layers} layers, {lm.n_heads} heads per layer")
    data = load_task_data(lm, seed=args.seed)
    ablation_study.run(lm, data, Path(args.out) / "ablation", n_seeds=args.seeds)
    _figures(args)


def _syntax(args: argparse.Namespace) -> None:
    from . import syntax_semantics
    from .model import load_lm, set_seed

    root = Path(args.out) / "syntax_semantics"
    for name in args.models:
        set_seed(args.seed)
        lm = load_lm(name, args.device)
        syntax_semantics.run(lm, root / name, seed=args.seed)
        del lm
    _figures(args)


def _figures(args: argparse.Namespace) -> None:
    from .plots import draw_all
    from .summary import write_summary

    out = Path(args.out)
    drawn = draw_all(out)
    print(f"figures: {', '.join(drawn) or 'none'}")
    if write_summary(out):
        print(f"tables: {out / 'summary.md'}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="gpt2dissect", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--out", default="results", help="results folder (default: results)")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--device", default=None, help="mps, cuda or cpu (default: best available)")

    p = sub.add_parser("ablation", help="run the ablation study (about 35 minutes on a laptop)")
    common(p)
    p.add_argument("--model", default="gpt2", help="model to ablate (default: gpt2)")
    p.add_argument("--seeds", type=int, default=5, help="repeats of each random ablation")
    p.set_defaults(run=_ablation)

    p = sub.add_parser("syntax", help="run the syntax and semantics study")
    common(p)
    p.add_argument("--models", nargs="+", default=list(MODELS), help="model sizes to run")
    p.set_defaults(run=_syntax)

    p = sub.add_parser("figures", help="redraw figures and tables from the saved results")
    p.add_argument("--out", default="results", help="results folder (default: results)")
    p.set_defaults(run=_figures)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
