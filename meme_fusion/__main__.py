"""Run the CHiPSAL experiments or generate a submission from a completed run."""

import argparse
import json
from pathlib import Path

import torch

from .data import LABELS, Memes
from .model import MODELS
from .train import predict, train


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train", help="Train and evaluate all folds")
    fit.add_argument("--task", required=True, choices=LABELS)
    fit.add_argument("--model", choices=MODELS, default="M7")
    fit.add_argument("--labels", type=Path, help="Optional separate index,label CSV")
    fit.add_argument("--epochs", type=int, default=50)
    fit.add_argument("--folds", type=int, default=5)
    fit.add_argument("--seed", type=int, default=42)
    submit = commands.add_parser("predict", help="Average probabilities across checkpoints")
    submit.add_argument("--output", type=Path, required=True)
    for command in (fit, submit):
        command.add_argument("--csv", type=Path, required=True)
        command.add_argument("--images", type=Path)
        command.add_argument("--ablated-images", type=Path)
        command.add_argument("--run", type=Path, required=True)
        command.add_argument("--batch-size", type=int, default=8)
        command.add_argument("--device", choices=["cpu", "cuda", "mps"],
                             default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or getattr(args, "epochs", 1) < 1:
        parser.error("Use positive batch size and epoch count")

    if args.command == "train":
        data = Memes(args.csv, args.model, args.task, args.images, args.ablated_images, args.labels)
        train(args, data)
    else:
        run = json.loads((args.run / "run.json").read_text(encoding="utf-8"))
        data = Memes(args.csv, run["model"], run["task"], args.images, args.ablated_images,
                     training=False)
        predict(args, data, run)


if __name__ == "__main__":
    main()
