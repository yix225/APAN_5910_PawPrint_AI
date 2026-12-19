
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split


DATA_ROOT = Path("data")
IMAGE_SIZE = 224
SEED = 42

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


# The 12 cat breeds in the Oxford-IIIT Pet dataset.
CAT_BREEDS = {
    "abyssinian",
    "bengal",
    "birman",
    "bombay",
    "british shorthair",
    "egyptian mau",
    "maine coon",
    "persian",
    "ragdoll",
    "russian blue",
    "siamese",
    "sphynx"
}


def normalize_name(name):
    return " ".join(
        name.lower()
        .replace("_", " ")
        .replace("-", " ")
        .split()
    )


def get_species(breed):
    if normalize_name(breed) in CAT_BREEDS:
        return "Cat"
    return "Dog"


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_transform(training=False, augment=True):

    if training and augment:
        return transforms.Compose([
            transforms.RandomResizedCrop(
                IMAGE_SIZE,
                scale=(0.75, 1.0)
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(
                brightness=0.15,
                contrast=0.15,
                saturation=0.15
            ),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD)
        ])

    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])




def get_datasets(augment=True, seed=SEED):

    # Check that the manually downloaded dataset exists.
    dataset_folder = DATA_ROOT / "oxford-iiit-pet"

    if not (dataset_folder / "images").is_dir():
        raise FileNotFoundError(
            f"Images folder not found: "
            f"{dataset_folder / 'images'}"
        )

    if not (dataset_folder / "annotations").is_dir():
        raise FileNotFoundError(
            f"Annotations folder not found: "
            f"{dataset_folder / 'annotations'}"
        )

    # Training dataset
    train_full = datasets.OxfordIIITPet(
        root=DATA_ROOT,
        split="trainval",
        target_types="category",
        download=False,
        transform=get_transform(
            training=True,
            augment=augment
        )
    )

    # Validation dataset
    val_full = datasets.OxfordIIITPet(
        root=DATA_ROOT,
        split="trainval",
        target_types="category",
        download=False,
        transform=get_transform(training=False)
    )

    # Test dataset
    test_data = datasets.OxfordIIITPet(
        root=DATA_ROOT,
        split="test",
        target_types="category",
        download=False,
        transform=get_transform(training=False)
    )

    # Read official training annotations.
    annotation_path = (
        dataset_folder
        / "annotations"
        / "trainval.txt"
    )

    labels = [
        int(line.split()[1]) - 1
        for line in annotation_path.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]

    assert len(labels) == len(train_full)

    indices = np.arange(len(train_full))

    # Split trainval into 80% training and 20% validation.
    train_indices, val_indices = train_test_split(
        indices,
        test_size=0.20,
        random_state=seed,
        stratify=labels
    )

    train_data = Subset(train_full, train_indices)
    val_data = Subset(val_full, val_indices)

    classes = train_full.classes

    assert len(classes) == 37

    cat_count = sum(
        get_species(name) == "Cat"
        for name in classes
    )

    assert cat_count == 12
    assert classes == test_data.classes

    return train_data, val_data, test_data, classes

def make_loader(dataset, batch_size=32, shuffle=False,
                workers=0):

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        generator=torch.Generator().manual_seed(SEED)
    )


def get_loaders(batch_size=32, augment=True, workers=0):

    train, val, test, classes = get_datasets(augment)

    return {
        "train": make_loader(
            train, batch_size, True, workers
        ),
        "val": make_loader(
            val, batch_size, False, workers
        ),
        "test": make_loader(
            test, batch_size, False, workers
        ),
        "classes": classes
    }


if __name__ == "__main__":

    set_seed()

    loaders = get_loaders()

    print("Device:", get_device())

    for name in ["train", "val", "test"]:
        print(
            name,
            len(loaders[name].dataset)
        )

    print("\nBreed categories:")

    for i, breed in enumerate(loaders["classes"]):
        print(i, breed, get_species(breed))

    images, labels = next(iter(loaders["train"]))

    print("\nImage batch shape:", images.shape)
    print("Label batch shape:", labels.shape)
