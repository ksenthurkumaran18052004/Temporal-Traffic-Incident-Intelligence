import argparse
import json
import os
import time

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
)
from torch.utils.data import ConcatDataset, DataLoader

from dataset import COLLISION_TYPES, TYPE_TO_IDX, build_datasets
from losses import MultiTaskLoss, compute_class_weights
from models import MODEL_VARIANTS, build_model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(MODEL_VARIANTS), required=True)
    p.add_argument("--fold-idx", type=int, default=0)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--real-csv", default="ACCIDENT/dataset/metadata-real.csv")
    p.add_argument("--real-root", default="ACCIDENT/dataset")
    p.add_argument("--synthetic-csv", default="ACCIDENT/dataset/metadata-synthetic.csv")
    p.add_argument("--synthetic-root", default="ACCIDENT/dataset")
    p.add_argument("--no-synthetic", action="store_true")
    p.add_argument("--num-frames", type=int, default=16)
    p.add_argument("--frame-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=7)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=16)
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--run-name", default=None)
    return p.parse_args()


def count_types(dataset):
    """Tallies collision-type counts across a dataset (or ConcatDataset of them)
    using the CSV directly, without touching any video files."""
    counts = [0] * len(COLLISION_TYPES)
    parts = dataset.datasets if isinstance(dataset, ConcatDataset) else [dataset]
    for part in parts:
        for t in part.df["type"]:
            counts[TYPE_TO_IDX[t]] += 1
    return counts


def run_epoch(model, loader, loss_fn, device, optimizer=None, collect_preds=False):
    is_train = optimizer is not None
    model.train(is_train)

    all_losses = []
    all_type_preds, all_type_true = [], []
    all_time_preds, all_time_true = [], []
    all_loc_preds, all_loc_true = [], []

    for batch in loader:
        clip = batch["clip"].to(device)
        targets = {
            "type": batch["type"].to(device),
            "time": batch["time"].to(device),
            "location": batch["location"].to(device),
        }

        with torch.set_grad_enabled(is_train):
            outputs = model(clip)
            loss, parts = loss_fn(outputs, targets)
            if is_train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

        all_losses.append(parts["total_loss"])
        all_type_preds.extend(outputs["type_logits"].argmax(dim=1).detach().cpu().tolist())
        all_type_true.extend(batch["type"].tolist())
        all_time_preds.extend(outputs["time"].detach().cpu().tolist())
        all_time_true.extend(batch["time"].tolist())
        all_loc_preds.extend(outputs["location"].detach().cpu().tolist())
        all_loc_true.extend(batch["location"].tolist())

    metrics = {
        "loss": float(np.mean(all_losses)),
        "accuracy": accuracy_score(all_type_true, all_type_preds),
        "macro_f1": f1_score(all_type_true, all_type_preds, average="macro", zero_division=0),
        "time_mae": mean_absolute_error(all_time_true, all_time_preds),
        "location_mae": mean_absolute_error(
            np.array(all_loc_true).reshape(-1), np.array(all_loc_preds).reshape(-1)
        ),
    }
    if collect_preds:
        metrics["type_true"] = all_type_true
        metrics["type_preds"] = all_type_preds
    return metrics


@torch.no_grad()
def report_attention(model, dataset, device, n=3):
    """Prints which frames the model attended to most, for a few samples --
    a concrete, inspectable answer to 'how do frames relate to the output'
    rather than a black box. Only meaningful for attention-pooling models."""
    if not model.use_attention:
        print("  (model has no attention pooling -- nothing to report)")
        return
    model.eval()
    for i in range(min(n, len(dataset))):
        item = dataset[i]
        clip = item["clip"].unsqueeze(0).to(device)
        out = model(clip, return_attention=True)
        weights = out["attention"][0].cpu().numpy()
        top_frame = int(weights.argmax())
        print(
            f"  sample '{item['path']}': attention peak at frame "
            f"{top_frame}/{len(weights)} (weight={weights[top_frame]:.3f}), "
            f"true type={COLLISION_TYPES[item['type'].item()]}"
        )


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Model: {args.model} | fold {args.fold_idx}/{args.n_folds}")

    train_set, val_set, test_set = build_datasets(
        args.real_csv, args.real_root,
        synthetic_csv=None if args.no_synthetic else args.synthetic_csv,
        synthetic_root=args.synthetic_root,
        num_frames=args.num_frames, frame_size=args.frame_size,
        fold_idx=args.fold_idx, n_folds=args.n_folds,
    )
    print(f"Train: {len(train_set)} clips | Val: {len(val_set)} clips | Test: {len(test_set)} clips")

    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_set, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    class_weights = compute_class_weights(count_types(train_set)).to(device)
    print(f"Class weights ({COLLISION_TYPES}): {class_weights.tolist()}")

    model = build_model(args.model).to(device)
    loss_fn = MultiTaskLoss(class_weights=class_weights)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    run_name = args.run_name or f"{args.model}_fold{args.fold_idx}"
    out_dir = os.path.join(args.out_dir, run_name)
    os.makedirs(out_dir, exist_ok=True)

    best_val_f1 = -1.0
    best_path = os.path.join(out_dir, "best.pt")
    epochs_without_improvement = 0
    stopped_epoch = args.epochs

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_metrics = run_epoch(model, train_loader, loss_fn, device, optimizer)
        val_metrics = run_epoch(model, val_loader, loss_fn, device)
        scheduler.step()
        dt = time.time() - t0

        print(
            f"[epoch {epoch}/{args.epochs}] "
            f"train_loss={train_metrics['loss']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} "
            f"val_time_mae={val_metrics['time_mae']:.4f} "
            f"val_loc_mae={val_metrics['location_mae']:.4f} "
            f"lr={scheduler.get_last_lr()[0]:.2e} "
            f"({dt:.1f}s)"
        )

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            epochs_without_improvement = 0
            torch.save(model.state_dict(), best_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping at epoch {epoch} (no val improvement for {args.patience} epochs)")
                stopped_epoch = epoch
                break

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    test_metrics = run_epoch(model, test_loader, loss_fn, device, collect_preds=True)
    print(
        f"[FINAL TEST -- touched once, best-val checkpoint] "
        f"test_acc={test_metrics['accuracy']:.4f} "
        f"test_macro_f1={test_metrics['macro_f1']:.4f} "
        f"test_time_mae={test_metrics['time_mae']:.4f} "
        f"test_loc_mae={test_metrics['location_mae']:.4f}"
    )

    print("Confusion matrix (rows=true, cols=predicted):")
    cm = confusion_matrix(test_metrics["type_true"], test_metrics["type_preds"], labels=list(range(5)))
    print("           " + " ".join(f"{t[:6]:>7}" for t in COLLISION_TYPES))
    for i, row in enumerate(cm):
        print(f"{COLLISION_TYPES[i]:>10} " + " ".join(f"{v:>7}" for v in row))
    print(classification_report(
        test_metrics["type_true"], test_metrics["type_preds"],
        target_names=COLLISION_TYPES, zero_division=0,
    ))

    print("Attention report:")
    report_attention(model, test_set, device)

    summary = {
        "model": args.model,
        "fold_idx": args.fold_idx,
        "n_folds": args.n_folds,
        "num_frames": args.num_frames,
        "stopped_epoch": stopped_epoch,
        "best_val_macro_f1": best_val_f1,
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],
        "test_time_mae": test_metrics["time_mae"],
        "test_location_mae": test_metrics["location_mae"],
        "confusion_matrix": cm.tolist(),
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    torch.save(model.state_dict(), os.path.join(out_dir, "last.pt"))
    print(f"Done. Best val macro F1: {best_val_f1:.4f}. Checkpoints+summary in {out_dir}")


if __name__ == "__main__":
    main()
