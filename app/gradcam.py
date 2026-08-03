"""
Grad-CAM explainability module.

Note: EfficientNet-B0 uses the SiLU (Swish) activation, which permits negative
outputs. Standard Grad-CAM's final ReLU step discards all negative-weighted
activations and produces a flat, all-zero heatmap on this architecture. This
implementation replaces that ReLU with an absolute-value operation, which
resolves the issue and produces spatially meaningful heatmaps.
"""

import base64
import io

import numpy as np
import torch
from PIL import Image
from matplotlib import cm


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None
        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, target_bin=5):
        self.model.eval()
        input_tensor = input_tensor.clone().requires_grad_(True)
        output = self.model(input_tensor)
        self.model.zero_grad()
        output[0, target_bin].backward()

        pooled_grads = torch.mean(self.gradients, dim=[0, 2, 3])
        activations = self.activations[0].clone()
        for i in range(activations.shape[0]):
            activations[i, :, :] *= pooled_grads[i]

        heatmap = torch.mean(activations, dim=0).cpu().numpy()
        heatmap = np.abs(heatmap)  # SiLU fix: abs() instead of ReLU clipping
        heatmap /= np.max(heatmap) + 1e-8
        return heatmap


def _jet_colormap():
    """matplotlib deprecated cm.get_cmap() in 3.9+ in favour of colormaps[]; support both."""
    try:
        return cm.colormaps["jet"]
    except AttributeError:
        return cm.get_cmap("jet")


def overlay_heatmap_base64(original_pil_image, heatmap, alpha=0.55, size=(384, 384)):
    """
    Blend a Grad-CAM heatmap onto the original image and return it as a
    base64-encoded PNG data URI, ready to drop straight into an <img src="...">.
    """
    base = original_pil_image.convert("RGB").resize(size)
    base_arr = np.asarray(base).astype(np.float32) / 255.0

    heatmap_img = Image.fromarray((heatmap * 255).astype(np.uint8)).resize(size, Image.BILINEAR)
    heatmap_arr = np.asarray(heatmap_img).astype(np.float32) / 255.0

    colored = _jet_colormap()(heatmap_arr)[:, :, :3]  # drop alpha channel from colormap
    blended = (1 - alpha) * base_arr + alpha * colored
    blended = np.clip(blended * 255, 0, 255).astype(np.uint8)

    out_img = Image.fromarray(blended)
    buf = io.BytesIO()
    out_img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"
