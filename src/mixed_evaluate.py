
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image

from src.data import (
    normalize_name,
    get_species
)

from src.predict import PetPredictor


# Only map equivalent breed names.
# Do not map related but genetically distinct breeds.
ALIASES = {
    "american pit bull terrier":
        "american pit bull terrier",
    "american pitbull terrier":
        "american pit bull terrier",
    "british short hair":
        "british shorthair",
    "mainecoon":
        "maine coon"
}


def canonical_breed(name):

    name = normalize_name(name)

    return ALIASES.get(name, name)


def parse_breeds(value):

    if pd.isna(value):
        return []

    return list(dict.fromkeys(
        canonical_breed(breed)
        for breed in str(value).split("|")
        if breed.strip()
    ))


def calculate_metrics(
    predictions,
    actual_breeds,
    vocabulary,
    k
):

    predictions = list(
        dict.fromkeys(predictions)
    )[:k]

    actual_breeds = set(actual_breeds)

    supported_breeds = (
        actual_breeds & vocabulary
    )

    matches = (
        set(predictions) & actual_breeds
    )

    return {
        f"precision_at_{k}":
            len(matches) / k,

        f"recall_at_{k}":
            len(matches) / len(actual_breeds)
            if actual_breeds
            else np.nan,

        f"supported_recall_at_{k}":
            len(matches & supported_breeds)
            / len(supported_breeds)
            if supported_breeds
            else np.nan,

        f"hit_at_{k}":
            int(len(matches) > 0),

        "breed_coverage":
            len(supported_breeds)
            / len(actual_breeds)
            if actual_breeds
            else np.nan
    }


def evaluate_external(
    checkpoint_path,
    csv_path
):

    predictor = PetPredictor(checkpoint_path)

    csv_path = Path(csv_path)

    data = pd.read_csv(csv_path)

    model_name = Path(checkpoint_path).stem

    records = []

    for _, row in data.iterrows():

        image_path = (
            csv_path.parent
            / row["image_path"]
        )

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        image = Image.open(image_path).convert("RGB")

        species = str(row["species"]).strip().title()

        if species not in {"Cat", "Dog"}:
            raise ValueError(
                f"Invalid species for {row['pet_id']}"
            )

        result = predictor.predict(
            image,
            top_k=5,
            species_override=species
        )

        predictions = [
            canonical_breed(p["breed"])
            for p in result["predictions"]
        ]

        actual_breeds = parse_breeds(
            row["dna_breeds"]
        )

        # Skip records with unknown DNA ancestry.
        if not actual_breeds:
            continue

        vocabulary = {
            canonical_breed(breed)
            for breed in predictor.classes
            if get_species(breed) == species
        }

        record = {
            "model": model_name,
            "pet_id": row["pet_id"],
            "species": species,
            "actual_dna_breeds": "|".join(actual_breeds),
            "predicted_breeds": "|".join(predictions),
            "automatic_species_correct":
                result["predicted_species"] == species,
            "top_score": result["top_score"],
            "entropy": result["normalized_entropy"]
        }

        # Evaluate breed agreement given known species.
        for k in [1, 3, 5]:

            metrics = calculate_metrics(
                predictions,
                actual_breeds,
                vocabulary,
                k
            )

            record.update(metrics)

        # Compare human guesses if available.
        human_predictions = parse_breeds(
            row.get("human_guesses", "")
        )

        record["human_guesses"] = "|".join(
            human_predictions
        )

        for k in [1, 3, 5]:

            # Compare only equal-length rankings.
            if len(human_predictions) >= k:

                human_metrics = calculate_metrics(
                    human_predictions,
                    actual_breeds,
                    vocabulary,
                    k
                )

                record[f"human_recall_at_{k}"] = (
                    human_metrics[f"recall_at_{k}"]
                )

                record[f"human_precision_at_{k}"] = (
                    human_metrics[f"precision_at_{k}"]
                )

            else:

                record[f"human_recall_at_{k}"] = np.nan
                record[f"human_precision_at_{k}"] = np.nan

        records.append(record)

    return pd.DataFrame(records)


def summarize(results):

    summaries = []

    for (model, species), group in results.groupby(
        ["model", "species"]
    ):

        summary = {
            "model": model,
            "species": species,
            "number_of_pets": len(group),
            "mean_breed_coverage":
                group["breed_coverage"].mean(),
            "species_accuracy":
                group["automatic_species_correct"].mean(),
            "supported_cases":
                int((group["breed_coverage"] > 0).sum())
        }

        for k in [1, 3, 5]:

            for metric in [
                "precision",
                "recall",
                "supported_recall",
                "hit"
            ]:

                column = f"{metric}_at_{k}"

                summary[column] = group[column].mean()

            # Human vs AI comparison on paired cases only.
            human_column = f"human_recall_at_{k}"

            paired = group[
                group[human_column].notna()
            ]

            summary[f"human_paired_cases_at_{k}"] = len(
                paired
            )

            summary[f"human_recall_at_{k}"] = (
                paired[human_column].mean()
            )

            summary[f"ai_paired_recall_at_{k}"] = (
                paired[f"recall_at_{k}"].mean()
            )

        summaries.append(summary)

    return pd.DataFrame(summaries)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--csv",
        default="data/external/dna_labels.csv"
    )

    parser.add_argument(
        "--checkpoint",
        nargs="+",
        required=True
    )

    args = parser.parse_args()

    all_results = []

    for path in args.checkpoint:

        results = evaluate_external(
            path,
            args.csv
        )

        all_results.append(results)

    combined = pd.concat(
        all_results,
        ignore_index=True
    )

    if combined.empty:
        raise ValueError(
            "No DNA-labeled evaluation records."
        )

    summary = summarize(combined)

    Path("results").mkdir(exist_ok=True)

    combined.to_csv(
        "results/mixed_breed_predictions.csv",
        index=False
    )

    summary.to_csv(
        "results/mixed_breed_metrics.csv",
        index=False
    )

    print(summary.to_string(index=False))
