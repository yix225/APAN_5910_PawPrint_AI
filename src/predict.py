
import argparse
import json

import numpy as np
import torch

from PIL import Image, ImageOps

from src.data import (
    get_transform,
    get_species,
    get_device
)

from src.evaluate import load_checkpoint


class PetPredictor:

    def __init__(self, checkpoint_path):

        self.device = get_device()

        self.model, self.checkpoint = load_checkpoint(
            checkpoint_path,
            self.device
        )

        self.classes = self.checkpoint["classes"]

        self.transform = get_transform(
            training=False
        )

    def prepare_image(self, image):

        image = ImageOps.exif_transpose(image)

        image = image.convert("RGB")

        tensor = self.transform(image)

        tensor = tensor.unsqueeze(0)

        return tensor.to(self.device)

    def predict(
        self,
        image,
        top_k=5,
        species_override=None
    ):

        tensor = self.prepare_image(image)

        with torch.inference_mode():

            logits = self.model(tensor)

            probabilities = torch.softmax(
                logits,
                dim=1
            )[0].cpu().numpy()

        cat_indices = [
            i for i, breed in enumerate(self.classes)
            if get_species(breed) == "Cat"
        ]

        dog_indices = [
            i for i, breed in enumerate(self.classes)
            if get_species(breed) == "Dog"
        ]

        cat_probability = float(
            probabilities[cat_indices].sum()
        )

        dog_probability = float(
            probabilities[dog_indices].sum()
        )

        predicted_species = (
            "Cat"
            if cat_probability >= dog_probability
            else "Dog"
        )

        selected_species = (
            species_override
            if species_override
            else predicted_species
        )

        selected_indices = (
            cat_indices
            if selected_species == "Cat"
            else dog_indices
        )

        # Conditional probabilities within selected species.
        selected_probabilities = probabilities[
            selected_indices
        ]

        selected_probabilities = (
            selected_probabilities
            / max(selected_probabilities.sum(), 1e-12)
        )

        rank = np.argsort(
            selected_probabilities
        )[::-1]

        predictions = []

        for local_index in rank[:top_k]:

            class_index = selected_indices[local_index]

            predictions.append({
                "breed": self.classes[class_index],
                "score": float(
                    selected_probabilities[local_index]
                ),
                "global_score": float(
                    probabilities[class_index]
                ),
                "class_index": int(class_index)
            })

        top_score = predictions[0]["score"]

        # Normalized entropy of the species-conditioned
        # breed distribution.
        p = np.clip(
            selected_probabilities,
            1e-12,
            1.0
        )

        entropy = float(
            -np.sum(p * np.log(p))
        )

        normalized_entropy = (
            entropy / np.log(len(p))
        )

        # Heuristic indicator, not verified mixed ancestry.
        if (
            top_score < 0.50
            or normalized_entropy > 0.65
        ):
            confidence_status = "Uncertain"

        elif top_score >= 0.80:
            confidence_status = "Concentrated"

        else:
            confidence_status = "Moderate"

        return {
            "predicted_species": predicted_species,
            "selected_species": selected_species,
            "cat_probability": cat_probability,
            "dog_probability": dog_probability,
            "predictions": predictions,
            "top_score": top_score,
            "normalized_entropy": normalized_entropy,
            "confidence_status": confidence_status
        }


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", required=True)

    parser.add_argument(
        "--species",
        choices=["Cat", "Dog"],
        default=None
    )

    args = parser.parse_args()

    predictor = PetPredictor(args.checkpoint)

    image = Image.open(args.image)

    result = predictor.predict(
        image,
        species_override=args.species
    )

    print(json.dumps(result, indent=2))
