
import numpy as np
import pytest
import torch

from src.models import build_model

from src.data import (
    get_species,
    normalize_name
)

from src.evaluate import (
    expected_calibration_error
)

from src.mixed_evaluate import (
    calculate_metrics
)


@pytest.mark.parametrize(
    "model_name",
    [
        "mlp",
        "cnn",
        "resnet_frozen",
        "resnet_finetune"
    ]
)
def test_model_output_shape(model_name):

    model = build_model(
        model_name,
        pretrained=False
    )

    model.eval()

    images = torch.randn(
        2, 3, 224, 224
    )

    with torch.no_grad():

        output = model(images)

    assert output.shape == (2, 37)


def test_softmax_probabilities():

    logits = torch.randn(2, 37)

    probabilities = torch.softmax(
        logits,
        dim=1
    )

    assert torch.allclose(
        probabilities.sum(dim=1),
        torch.ones(2),
        atol=1e-6
    )


def test_species_mapping():

    assert get_species("Persian") == "Cat"
    assert get_species("Siamese") == "Cat"
    assert get_species("British_Shorthair") == "Cat"

    assert get_species("Beagle") == "Dog"
    assert get_species("Boxer") == "Dog"


def test_name_normalization():

    assert normalize_name(
        "British_Shorthair"
    ) == "british shorthair"


def test_frozen_resnet():

    model = build_model(
        "resnet_frozen",
        pretrained=False
    )

    assert not any(
        p.requires_grad
        for p in model.layer4.parameters()
    )

    assert all(
        p.requires_grad
        for p in model.fc.parameters()
    )


def test_finetuned_resnet():

    model = build_model(
        "resnet_finetune",
        pretrained=False
    )

    assert all(
        p.requires_grad
        for p in model.layer4.parameters()
    )

    assert not any(
        p.requires_grad
        for p in model.layer1.parameters()
    )


def test_mixed_breed_metrics():

    predictions = [
        "beagle",
        "boxer",
        "pug"
    ]

    actual = [
        "beagle",
        "boxer",
        "labrador retriever"
    ]

    vocabulary = {
        "beagle",
        "boxer",
        "pug"
    }

    result = calculate_metrics(
        predictions,
        actual,
        vocabulary,
        k=3
    )

    assert np.isclose(
        result["precision_at_3"],
        2 / 3
    )

    assert np.isclose(
        result["recall_at_3"],
        2 / 3
    )

    assert np.isclose(
        result["supported_recall_at_3"],
        1.0
    )


def test_unsupported_breed():

    result = calculate_metrics(
        ["beagle", "pug"],
        ["labrador retriever"],
        {"beagle", "pug"},
        k=2
    )

    assert result["breed_coverage"] == 0

    assert result["recall_at_2"] == 0

    assert np.isnan(
        result["supported_recall_at_2"]
    )


def test_calibration_error():

    ece = expected_calibration_error(
        confidences=[0.8, 0.8],
        correctness=[1, 1]
    )

    assert np.isclose(
        ece,
        0.2
    )
