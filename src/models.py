
import torch
import torch.nn as nn
from torchvision.models import (
    resnet18,
    ResNet18_Weights
)


# ========================================
# Model A: Fully Connected Baseline
# ========================================

class PetMLP(nn.Module):

    def __init__(self, num_classes=37):
        super().__init__()

        self.network = nn.Sequential(
            # Reduce spatial size before flattening.
            nn.AdaptiveAvgPool2d((32, 32)),

            nn.Flatten(),

            nn.Linear(3 * 32 * 32, 512),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.network(x)


# ========================================
# Model B: Custom CNN
# ========================================

class PetCNN(nn.Module):

    def __init__(self, num_classes=37, dropout=0.3):
        super().__init__()

        self.features = nn.Sequential(

            # Block 1
            nn.Conv2d(
                3, 32,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 2
            nn.Conv2d(
                32, 64,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 3
            nn.Conv2d(
                64, 128,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 4
            nn.Conv2d(
                128, 256,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),

            nn.Linear(256, 128),
            nn.ReLU(),

            nn.Dropout(dropout),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):

        x = self.features(x)
        x = self.pool(x)
        x = self.classifier(x)

        return x


# ========================================
# Model C and D: ResNet18
# ========================================

def build_resnet(
    num_classes=37,
    mode="frozen",
    pretrained=True
):

    weights = (
        ResNet18_Weights.DEFAULT
        if pretrained
        else None
    )

    model = resnet18(weights=weights)

    # Initially freeze all pretrained parameters.
    for parameter in model.parameters():
        parameter.requires_grad = False

    if mode == "finetune":

        # Fine-tune the final convolutional stage.
        for parameter in model.layer4.parameters():
            parameter.requires_grad = True

    elif mode != "frozen":
        raise ValueError(f"Unknown mode: {mode}")

    input_features = model.fc.in_features

    # Replace ImageNet's classification head.
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(input_features, num_classes)
    )

    return model


def build_model(
    name,
    num_classes=37,
    pretrained=True,
    dropout=0.3
):

    if name == "mlp":
        return PetMLP(num_classes)

    if name == "cnn":
        return PetCNN(num_classes, dropout)

    if name == "resnet_frozen":
        return build_resnet(
            num_classes,
            mode="frozen",
            pretrained=pretrained
        )

    if name == "resnet_finetune":
        return build_resnet(
            num_classes,
            mode="finetune",
            pretrained=pretrained
        )

    raise ValueError(f"Unknown model: {name}")


def get_cam_layer(model, name):

    if name == "cnn":
        return model.features[-2]

    if name.startswith("resnet"):
        return model.layer4[-1]

    return None


def count_parameters(model):

    total = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    return total, trainable


if __name__ == "__main__":

    x = torch.randn(2, 3, 224, 224)

    for name in [
        "mlp",
        "cnn",
        "resnet_frozen",
        "resnet_finetune"
    ]:

        model = build_model(
            name,
            pretrained=False
        )

        model.eval()

        with torch.no_grad():
            output = model(x)

        total, trainable = count_parameters(model)

        print("\nModel:", name)
        print("Output shape:", output.shape)
        print("Total parameters:", total)
        print("Trainable parameters:", trainable)
