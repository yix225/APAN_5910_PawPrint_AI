
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)

from src.data import (
    get_loaders,
    get_device,
    get_species
)

from src.models import build_model


def load_checkpoint(path, device):

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    model = build_model(
        checkpoint["model_name"],
        num_classes=len(checkpoint["classes"]),
        pretrained=False,
        dropout=checkpoint.get("dropout", 0.3)
    )

    model.load_state_dict(
        checkpoint["model_state"]
    )

    model.to(device)
    model.eval()

    return model, checkpoint


def expected_calibration_error(
    confidences,
    correctness,
    bins=10
):

    confidences = np.asarray(confidences)
    correctness = np.asarray(correctness)

    ece = 0.0

    edges = np.linspace(0, 1, bins + 1)

    for i in range(bins):

        lower = edges[i]
        upper = edges[i + 1]

        mask = (
            (confidences >= lower)
            &
            (
                (confidences < upper)
                if i < bins - 1
                else (confidences <= upper)
            )
        )

        if mask.sum() == 0:
            continue

        bin_accuracy = correctness[mask].mean()
        bin_confidence = confidences[mask].mean()

        ece += (
            mask.mean()
            * abs(bin_accuracy - bin_confidence)
        )

    return float(ece)


def evaluate_model(
    checkpoint_path,
    loader,
    classes,
    device,
    split="test"
):

    model, checkpoint = load_checkpoint(
        checkpoint_path,
        device
    )

    assert checkpoint["classes"] == classes

    run_name = checkpoint_path.stem

    all_labels = []
    all_predictions = []
    all_top3 = []
    all_top5 = []
    all_confidences = []
    predicted_species = []

    cat_indices = [
        i for i, breed in enumerate(classes)
        if get_species(breed) == "Cat"
    ]

    with torch.inference_mode():

        for images, labels in loader:

            images = images.to(device)

            logits = model(images)

            probabilities = torch.softmax(
                logits,
                dim=1
            )

            confidence, predictions = probabilities.max(dim=1)

            top5 = probabilities.topk(
                5,
                dim=1
            ).indices

            top3 = top5[:, :3]

            cat_probability = probabilities[
                :, cat_indices
            ].sum(dim=1)

            predicted_species.extend([
                "Cat" if p >= 0.5 else "Dog"
                for p in cat_probability.cpu().tolist()
            ])

            all_labels.extend(labels.tolist())

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_confidences.extend(
                confidence.cpu().tolist()
            )

            all_top3.extend(
                top3.cpu().tolist()
            )

            all_top5.extend(
                top5.cpu().tolist()
            )

    y_true = np.asarray(all_labels)
    y_pred = np.asarray(all_predictions)
    top3 = np.asarray(all_top3)
    top5 = np.asarray(all_top5)

    top1_accuracy = accuracy_score(
        y_true,
        y_pred
    )

    top3_accuracy = np.mean(
        np.any(top3 == y_true[:, None], axis=1)
    )

    top5_accuracy = np.mean(
        np.any(top5 == y_true[:, None], axis=1)
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )
    )

    true_species = np.array([
        get_species(classes[label])
        for label in y_true
    ])

    predicted_species = np.array(predicted_species)

    cat_mask = true_species == "Cat"
    dog_mask = true_species == "Dog"

    species_accuracy = accuracy_score(
        true_species,
        predicted_species
    )

    ece = expected_calibration_error(
        all_confidences,
        y_true == y_pred
    )

    metrics = {
        "model": run_name,
        "architecture": checkpoint["model_name"],
        "split": split,
        "top1_accuracy": top1_accuracy,
        "top3_accuracy": float(top3_accuracy),
        "top5_accuracy": float(top5_accuracy),
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
        "species_accuracy": species_accuracy,
        "cat_accuracy": accuracy_score(
            y_true[cat_mask],
            y_pred[cat_mask]
        ),
        "dog_accuracy": accuracy_score(
            y_true[dog_mask],
            y_pred[dog_mask]
        ),
        "calibration_error": ece
    }

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    # Individual prediction records.
    records = []

    for i in range(len(y_true)):

        records.append({
            "sample_index": i,
            "true_breed": classes[y_true[i]],
            "predicted_breed": classes[y_pred[i]],
            "species": true_species[i],
            "predicted_species": predicted_species[i],
            "confidence": all_confidences[i],
            "correct": bool(y_true[i] == y_pred[i]),
            "top5_predictions": "|".join(
                classes[j] for j in top5[i]
            )
        })

    pd.DataFrame(records).to_csv(
        results_dir / f"{run_name}_{split}_predictions.csv",
        index=False
    )

    # Classification report.
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(classes))),
        target_names=classes,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).transpose().to_csv(
        results_dir / f"{run_name}_{split}_classification.csv"
    )

    # Confusion matrix.
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(classes))),
        normalize="true"
    )

    plt.figure(figsize=(15, 12))

    sns.heatmap(
        cm,
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        vmin=0,
        vmax=1
    )

    plt.title(
        f"Normalized Confusion Matrix: {run_name}"
    )

    plt.xlabel("Predicted breed")
    plt.ylabel("True breed")

    plt.tight_layout()

    plt.savefig(
        results_dir / f"{run_name}_{split}_confusion.png",
        dpi=150
    )

    plt.close()

    return metrics


def main(args):

    device = get_device()

    loaders = get_loaders(
        batch_size=args.batch_size,
        augment=False
    )

    if args.checkpoint:
        paths = [
            Path(p)
            for p in args.checkpoint
        ]
    else:
        paths = sorted(
            Path("checkpoints").glob("*.pt")
        )

        paths = [
            p for p in paths
            if p.stem != "smoke_test"
        ]

    if not paths:
        raise RuntimeError(
            "No trained checkpoints found."
        )

    results = []

    for path in paths:

        print("Evaluating:", path)

        metrics = evaluate_model(
            path,
            loaders[args.split],
            loaders["classes"],
            device,
            args.split
        )

        results.append(metrics)

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        "macro_f1",
        ascending=False
    )

    output_file = (
        "results/model_comparison.csv"
        if args.split == "test"
        else "results/validation_comparison.csv"
    )

    comparison.to_csv(
        output_file,
        index=False
    )

    print(comparison.to_string(index=False))


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        nargs="+",
        default=None
    )

    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32
    )

    args = parser.parse_args()

    main(args)
