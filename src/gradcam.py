
import numpy as np
import torch

from matplotlib import colormaps
from PIL import Image, ImageOps

from src.models import get_cam_layer


def generate_gradcam(
    predictor,
    image,
    class_index
):

    model = predictor.model
    model.eval()

    model_name = predictor.checkpoint["model_name"]

    target_layer = get_cam_layer(
        model,
        model_name
    )

    if target_layer is None:
        raise ValueError(
            "Grad-CAM requires a convolutional model."
        )

    activation = {}

    def forward_hook(module, inputs, output):
        activation["value"] = output

    handle = target_layer.register_forward_hook(
        forward_hook
    )

    try:

        # Input gradients are required even when
        # pretrained backbone parameters are frozen.
        tensor = predictor.prepare_image(
            image
        ).detach().requires_grad_(True)

        with torch.enable_grad():

            logits = model(tensor)

            score = logits[0, class_index]

            feature_maps = activation["value"]

            gradients = torch.autograd.grad(
                outputs=score,
                inputs=feature_maps
            )[0]

            # Channel importance weights.
            weights = gradients.mean(
                dim=(2, 3),
                keepdim=True
            )

            # Weighted combination of feature maps.
            cam = (
                weights * feature_maps
            ).sum(dim=1)

            cam = torch.relu(cam)

        cam = cam[0].detach().cpu().numpy()

        cam -= cam.min()

        if cam.max() > 0:
            cam /= cam.max()

        heatmap_image = Image.fromarray(
            np.uint8(cam * 255)
        )

        original = ImageOps.exif_transpose(
            image
        ).convert("RGB")

        # Match the non-cropped inference transformation.
        original = original.resize((224, 224))

        heatmap_image = heatmap_image.resize(
            original.size,
            Image.Resampling.BILINEAR
        )

        heatmap = (
            np.asarray(heatmap_image)
            .astype(np.float32)
            / 255.0
        )

        colored_heatmap = colormaps["jet"](
            heatmap
        )[:, :, :3]

        original_array = (
            np.asarray(original)
            .astype(np.float32)
            / 255.0
        )

        overlay = (
            0.60 * original_array
            + 0.40 * colored_heatmap
        )

        overlay = np.clip(
            overlay * 255,
            0,
            255
        ).astype(np.uint8)

        return Image.fromarray(overlay)

    finally:

        handle.remove()
