
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from torchvision.datasets import OxfordIIITPet

from src.data import (
    DATA_ROOT,
    get_species,
    get_datasets
)


def main():

    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)

    train, val, test, classes = get_datasets()

    annotation_dir = (
        DATA_ROOT
        / "oxford-iiit-pet"
        / "annotations"
    )

    records = []

    for split in ["trainval", "test"]:

        annotation_file = (
            annotation_dir / f"{split}.txt"
        )

        for line in annotation_file.read_text().splitlines():

            if not line.strip() or line.startswith("#"):
                continue

            image_id, label, species_id, _ = line.split()

            label = int(label) - 1

            records.append({
                "image_id": image_id,
                "breed": classes[label],
                "species": get_species(classes[label]),
                "official_split": split
            })

    df = pd.DataFrame(records)

    df.to_csv(
        output_dir / "dataset_metadata.csv",
        index=False
    )

    # Plot 1: Breed distribution.
    breed_counts = (
        df.groupby("breed")
        .size()
        .sort_values()
    )

    plt.figure(figsize=(10, 12))

    breed_counts.plot(kind="barh")

    plt.title("Number of Images by Breed")
    plt.xlabel("Image count")

    plt.tight_layout()

    plt.savefig(
        output_dir / "breed_distribution.png",
        dpi=150
    )

    plt.close()

    # Plot 2: Cat vs. dog distribution.
    species_counts = df["species"].value_counts()

    plt.figure(figsize=(6, 5))

    species_counts.plot(
        kind="bar",
        rot=0
    )

    plt.title("Species Distribution")
    plt.ylabel("Number of images")

    plt.tight_layout()

    plt.savefig(
        output_dir / "species_distribution.png",
        dpi=150
    )

    plt.close()

    # Plot 3: Dataset split.
    splits = pd.Series({
        "Training": len(train),
        "Validation": len(val),
        "Test": len(test)
    })

    plt.figure(figsize=(6, 5))

    splits.plot(kind="bar", rot=0)

    plt.title("Dataset Split")
    plt.ylabel("Number of images")

    plt.tight_layout()

    plt.savefig(
        output_dir / "dataset_split.png",
        dpi=150
    )

    plt.close()

    # Plot 4: Sample pet photographs.
    raw_data = OxfordIIITPet(
        root=DATA_ROOT,
        split="trainval",
        download=False
    )

    fig, axes = plt.subplots(
        3, 4,
        figsize=(12, 9)
    )

    selected = df[
        df["official_split"] == "trainval"
    ].reset_index(drop=True)

    examples = pd.concat([
        selected[
            selected["species"] == "Cat"
        ].sample(6, random_state=42),

        selected[
            selected["species"] == "Dog"
        ].sample(6, random_state=42)
    ])

    for ax, index in zip(
        axes.flat,
        examples.index
    ):

        image, label = raw_data[index]

        ax.imshow(image)

        ax.set_title(
            classes[label],
            fontsize=9
        )

        ax.axis("off")

    plt.tight_layout()

    plt.savefig(
        output_dir / "sample_pet_images.png",
        dpi=150
    )

    plt.close()

    print("Total images:", len(df))
    print(df["species"].value_counts())
    print("EDA results saved.")


if __name__ == "__main__":
    main()
