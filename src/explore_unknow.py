
import argparse
from pathlib import Path

import pandas as pd

from PIL import Image

from src.predict import PetPredictor


def analyze_unknown(csv_path, checkpoint_path):

    csv_path = Path(csv_path)

    df = pd.read_csv(csv_path)

    predictor = PetPredictor(
        checkpoint_path
    )

    results = []

    for _, row in df.iterrows():

        image_path = (
            csv_path.parent
            / row["image_path"]
        )

        if not image_path.exists():

            print("Missing image:", image_path)
            continue

        image = Image.open(image_path)

        result = predictor.predict(image)

        record = {
            "pet_id": row["pet_id"],
            "known_species": row["species"],
            "predicted_species":
                result["predicted_species"],
            "species_correct":
                str(row["species"]).title()
                == result["predicted_species"],
            "reported_breed":
                row.get("reported_breed", ""),
            "top_prediction":
                result["predictions"][0]["breed"],
            "top_score": result["top_score"],
            "entropy": result["normalized_entropy"],
            "confidence_status":
                result["confidence_status"],
            "top5_predictions": "|".join(
                item["breed"]
                for item in result["predictions"]
            )
        }

        results.append(record)

    output = pd.DataFrame(results)

    Path("results").mkdir(exist_ok=True)

    output.to_csv(
        "results/unknown_pet_predictions.csv",
        index=False
    )

    print(output.to_string(index=False))

    return output


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--csv",
        default="data/external/unknown_pets.csv"
    )

    parser.add_argument(
        "--checkpoint",
        required=True
    )

    args = parser.parse_args()

    analyze_unknown(
        args.csv,
        args.checkpoint
    )
