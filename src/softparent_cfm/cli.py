"""Run SoftParent-CFM or manage verified checkpoints."""

import argparse
from pathlib import Path

from softparent_cfm.weights import CACHE, CATALOG, PRIMARY, fetch, verify


def run(args):
    import numpy as np
    import torch

    from softparent_cfm.inference import demo_inputs, load_model, predict, prepare

    if args.output.exists():
        raise ValueError(f"{args.output} already exists, choose a new output path")
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    elif not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("CUDA inference requires a BF16-capable GPU")
    if args.command == "demo":
        data = demo_inputs()
        window = prepare(data)
    else:
        with np.load(args.input, allow_pickle=False) as source:
            window = prepare(source, args.exact)
    path = args.weights or fetch()
    model = load_model(path, args.device)
    result = predict(
        model,
        window,
        draws=args.draws,
        steps=args.steps,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    if args.command == "demo":
        result.update(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as out:
        np.savez_compressed(out, checkpoint=path.name, **result)
    print(f"Saved {args.output} with {args.draws} draws. Raw quantiles are uncalibrated.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    weights = commands.add_parser("weights", help="download or verify published checkpoints")
    choice = weights.add_mutually_exclusive_group()
    choice.add_argument("--name", choices=sorted(CATALOG), default=PRIMARY)
    choice.add_argument("--all", action="store_true", help="all 26 research PT files")
    weights.add_argument("--directory", type=Path, default=CACHE)
    weights.add_argument("--verify-only", action="store_true")
    for name, help_text in [
        ("demo", "run a short synthetic example"),
        ("predict", "process an aligned NPZ window"),
    ]:
        cmd = commands.add_parser(name, help=help_text)
        if name == "predict":
            cmd.add_argument("input", type=Path)
            cmd.add_argument(
                "--exact", action="store_true", help="trusted coarse field, no offset fit"
            )
        cmd.add_argument("--output", required=True, type=Path)
        cmd.add_argument(
            "--weights", type=Path, help="official checkpoint, default downloads seed 1127"
        )
        cmd.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
        cmd.add_argument("--steps", type=int, default=2 if name == "demo" else 32)
        cmd.add_argument("--draws", type=int, default=2 if name == "demo" else 16)
        cmd.add_argument("--batch-size", type=int, default=4)
        cmd.add_argument("--seed", type=int, default=1127)
    args = parser.parse_args()
    try:
        if args.command == "weights":
            names = [n for n in CATALOG if n.endswith(".pt")] if args.all else [args.name]
            for name in names:
                print(
                    verify(args.directory / name, name)
                    if args.verify_only
                    else fetch(name, args.directory)
                )
        else:
            run(args)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
