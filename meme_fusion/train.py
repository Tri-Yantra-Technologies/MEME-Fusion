"""Stratified evaluation and prediction from the best epoch of each fold."""

import csv
import json
import random

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils import resample
from torch import nn
from torch.utils.data import DataLoader, Subset

from .data import LABELS
from .model import BGE_REV, CLIP_REV, MemeFusion, tokenizer_for


def inputs(batch, device):
    return {k: v.to(device) for k, v in batch.items() if k != "labels"}


@torch.inference_mode()
def probabilities(model, loader, device):
    model.eval()
    scores = torch.cat([model(**inputs(batch, device)).softmax(1).cpu() for batch in loader])
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite model predictions")
    return scores


def metrics(labels, scores):
    predictions = scores.argmax(1).numpy()
    return {
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(labels, predictions)),
    }


def trainable(model):
    # Frozen tensors come from the pinned encoder revisions.
    return {name: p for name, p in model.named_parameters() if p.requires_grad}


def fit(args, data, train_idx, val_loader, val_labels, path):
    model = MemeFusion(args.model, len(LABELS[args.task])).to(args.device)
    loader = DataLoader(Subset(data, train_idx), batch_size=args.batch_size, shuffle=True)
    counts = torch.bincount(torch.tensor(data.labels)[train_idx]).float()
    weights = (counts.max() / counts).pow(0.3)
    criterion = nn.CrossEntropyLoss(weight=weights.to(args.device), label_smoothing=0.1)
    params = trainable(model)
    optimizer = torch.optim.AdamW(params.values(), lr=2e-5, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5
    )
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(**inputs(batch, args.device))
            loss = criterion(logits, batch["labels"].to(args.device))
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            optimizer.step()
        scores = probabilities(model, val_loader, args.device)
        f1 = metrics(val_labels, scores)["macro_f1"]
        print(f"{path.stem} epoch {epoch}   macro-F1 {f1:.4f}", flush=True)
        scheduler.step(f1)
        if f1 > best:
            best, best_epoch, best_scores = f1, epoch, scores
            torch.save({k: v.detach().cpu() for k, v in params.items()}, path)
        elif epoch - best_epoch >= 10:
            break
    return best_scores, best_epoch


def train(args, data):
    y = np.asarray(data.labels)
    if args.folds < 2 or np.bincount(y, minlength=len(LABELS[args.task])).min() < args.folds:
        raise ValueError("Use at least two folds and at least one example per class per fold")
    splits = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    members = 3 if args.model == "M6" else 1
    args.run.mkdir(parents=True, exist_ok=False)
    data.tokenizer = tokenizer_for(args.model)
    results = []
    for fold, (train_idx, val_idx) in enumerate(splits.split(data.names, y), 1):
        val_loader = DataLoader(Subset(data, val_idx), batch_size=args.batch_size)
        votes, epochs = [], []
        for member in range(1, members + 1):
            seed = args.seed + (fold - 1) * members + member - 1
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            idx = train_idx
            if members > 1:
                idx = resample(train_idx, stratify=y[train_idx], random_state=seed)
            path = args.run / f"fold-{fold}-{member}.pt"
            scores, epoch = fit(args, data, idx, val_loader, y[val_idx], path)
            votes.append(scores)
            epochs.append(epoch)
        result = metrics(y[val_idx], torch.stack(votes).mean(0))
        results.append({"fold": fold, "best_epochs": epochs, **result})

    summary = {
        "task": args.task, "model": args.model, "seed": args.seed, "epochs": args.epochs,
        "batch_size": args.batch_size, "folds": args.folds, "members": members,
        "clip_revision": CLIP_REV, "bge_revision": BGE_REV,
        "scores": results,
        "mean_macro_f1": float(np.mean([row["macro_f1"] for row in results])),
        "mean_accuracy": float(np.mean([row["accuracy"] for row in results])),
    }
    (args.run / "run.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Mean fold macro-F1 {summary['mean_macro_f1']:.4f}")


def predict(args, data, run):
    if (run["clip_revision"], run["bge_revision"]) != (CLIP_REV, BGE_REV):
        raise ValueError("Use the encoder revisions recorded in run.json")
    if args.output.exists():
        raise FileExistsError(args.output)
    data.tokenizer = tokenizer_for(run["model"])
    loader = DataLoader(data, batch_size=args.batch_size)
    model = MemeFusion(run["model"], len(LABELS[run["task"]])).to(args.device)
    expected = trainable(model).keys()
    votes = []
    for fold in range(1, run["folds"] + 1):
        for member in range(1, run["members"] + 1):
            path = args.run / f"fold-{fold}-{member}.pt"
            state = torch.load(path, map_location="cpu", weights_only=True)
            if state.keys() != expected:
                raise ValueError(f"Missing or unexpected checkpoint parameters in {path}")
            model.load_state_dict(state, strict=False)
            del state
            votes.append(probabilities(model, loader, args.device))
    labels = torch.stack(votes).mean(0).argmax(1).tolist()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["index", "label"])
        writer.writerows(sorted(zip(data.names, labels, strict=True)))
    print(f"Wrote {len(labels)} predictions to {args.output}")
