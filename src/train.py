
import argparse
import time
from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from tqdm import tqdm

from src.data import (
    get_loaders,
    get_device,
    set_seed
)

from src.models import (
    build_model,
    count_parameters
)


def configure_training_mode(model, model_name):

    model.train()

    # Keep frozen batch normalization statistics unchanged.
    if model_name.startswith("resnet"):

        for module in model.modules():

            if isinstance(module, nn.BatchNorm2d):

                if not any(
                    p.requires_grad
                    for p in module.parameters()
                ):
                    module.eval()


def run_epoch(
    model,
    loader,
    criterion,
    device,
    model_name,
    optimizer=None
):

    training = optimizer is not None

    if training:
        configure_training_mode(model, model_name)
    else:
        model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    progress = tqdm(
        loader,
        desc="Training" if training else "Validation",
        leave=False
    )

    with torch.set_grad_enabled(training):

        for images, labels in progress:

            images = images.to(device)
            labels = labels.to(device)

            if training:
                optimizer.zero_grad()

            # Forward propagation
            logits = model(images)

            # Compute cross-entropy loss.
            loss = criterion(logits, labels)

            if training:

                # Backpropagation
                loss.backward()

                # Update weights
                optimizer.step()

            predictions = logits.argmax(dim=1)

            total_loss += loss.item() * labels.size(0)

            total_correct += (
                predictions == labels
            ).sum().item()

            total_samples += labels.size(0)

            progress.set_postfix(
                loss=f"{loss.item():.4f}"
            )

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples
    }


def plot_history(history, output_path):

    history = pd.DataFrame(history)

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 4)
    )

    axes[0].plot(
        history["epoch"],
        history["train_loss"],
        label="Training"
    )

    axes[0].plot(
        history["epoch"],
        history["val_loss"],
        label="Validation"
    )

    axes[0].set_title("Cross-Entropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(
        history["epoch"],
        history["train_accuracy"],
        label="Training"
    )

    axes[1].plot(
        history["epoch"],
        history["val_accuracy"],
        label="Validation"
    )

    axes[1].set_title("Classification Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)

    plt.close(fig)


def train(args):

    set_seed()

    device = get_device()

    print("Training device:", device)

    loaders = get_loaders(
        batch_size=args.batch_size,
        augment=not args.no_augment,
        workers=args.workers
    )

    classes = loaders["classes"]

    model = build_model(
        args.model,
        num_classes=len(classes),
        dropout=args.dropout
    ).to(device)

    # Optional: start fine-tuning from the trained frozen model.
    if args.init_checkpoint:

        checkpoint = torch.load(
            args.init_checkpoint,
            map_location="cpu",
            weights_only=True
        )

        assert checkpoint["classes"] == classes

        model.load_state_dict(
            checkpoint["model_state"]
        )

    total_params, trainable_params = count_parameters(model)

    print("Total parameters:", total_params)
    print("Trainable parameters:", trainable_params)

    criterion = nn.CrossEntropyLoss()

    if args.model == "resnet_finetune":

        optimizer = torch.optim.AdamW(
            [
                {
                    "params": model.layer4.parameters(),
                    "lr": args.lr * 0.1
                },
                {
                    "params": model.fc.parameters(),
                    "lr": args.lr
                }
            ],
            weight_decay=1e-4
        )

    else:

        optimizer = torch.optim.AdamW(
            [
                p for p in model.parameters()
                if p.requires_grad
            ],
            lr=args.lr,
            weight_decay=1e-4
        )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    checkpoint_dir = Path("checkpoints")
    results_dir = Path("results")

    checkpoint_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)

    run_name = args.run_name or args.model

    best_val_loss = float("inf")
    patience_counter = 0
    history = []

    start_time = time.time()

    for epoch in range(1, args.epochs + 1):

        train_metrics = run_epoch(
            model,
            loaders["train"],
            criterion,
            device,
            args.model,
            optimizer
        )

        val_metrics = run_epoch(
            model,
            loaders["val"],
            criterion,
            device,
            args.model
        )

        scheduler.step(val_metrics["loss"])

        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "learning_rate": optimizer.param_groups[-1]["lr"]
        }

        history.append(row)

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Train loss: {row['train_loss']:.4f} | "
            f"Train acc: {row['train_accuracy']:.4f} | "
            f"Val loss: {row['val_loss']:.4f} | "
            f"Val acc: {row['val_accuracy']:.4f}"
        )

        if val_metrics["loss"] < best_val_loss - 1e-5:

            best_val_loss = val_metrics["loss"]
            patience_counter = 0

            torch.save(
                {
                    "model_name": args.model,
                    "run_name": run_name,
                    "model_state": model.state_dict(),
                    "classes": classes,
                    "epoch": epoch,
                    "val_loss": best_val_loss,
                    "val_accuracy": val_metrics["accuracy"],
                    "dropout": args.dropout,
                    "augmentation": not args.no_augment,
                    "learning_rate": args.lr,
                    "total_parameters": total_params,
                    "trainable_parameters": trainable_params
                },
                checkpoint_dir / f"{run_name}.pt"
            )

            print("Best model saved.")

        else:
            patience_counter += 1

        pd.DataFrame(history).to_csv(
            results_dir / f"{run_name}_history.csv",
            index=False
        )

        if patience_counter >= args.patience:
            print("Early stopping.")
            break

    plot_history(
        history,
        results_dir / f"{run_name}_curves.png"
    )

    elapsed = time.time() - start_time

    pd.DataFrame([{
        "run_name": run_name,
        "architecture": args.model,
        "training_seconds": elapsed,
        "epochs_completed": len(history),
        "best_validation_loss": best_val_loss
    }]).to_csv(
        results_dir / f"{run_name}_training_summary.csv",
        index=False
    )

    print(f"Training completed in {elapsed:.1f} seconds.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=[
            "mlp",
            "cnn",
            "resnet_frozen",
            "resnet_finetune"
        ],
        required=True
    )

    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--workers", type=int, default=0)

    parser.add_argument("--run-name", default=None)
    parser.add_argument("--init-checkpoint", default=None)

    parser.add_argument(
        "--no-augment",
        action="store_true"
    )

    args = parser.parse_args()

    train(args)
