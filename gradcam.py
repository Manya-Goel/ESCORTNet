"""Grad-CAM++ (Chattopadhay et al., 2018), hooked on the CNN branch's last
convolutional layer, per the reference diagram's Explainability Module.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F


class GradCAMPlusPlus:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None

        self._fwd_handle = target_layer.register_forward_hook(self._save_activations)
        self._bwd_handle = target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def remove_hooks(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def generate(self, image: torch.Tensor, class_idx: int | None = None) -> tuple[np.ndarray, int]:
        """image: (1, C, H, W). Returns (cam as HxW float32 in [0,1], class_idx used)."""
        self.model.zero_grad(set_to_none=True)
        logits = self.model(image)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())

        score = logits[0, class_idx]
        score.backward()

        A = self.activations[0]        # (C, H, W)
        grads = self.gradients[0]      # (C, H, W)

        grads_2 = grads.pow(2)
        grads_3 = grads.pow(3)
        sum_A = A.sum(dim=(1, 2), keepdim=True)

        denom = 2 * grads_2 + sum_A * grads_3
        denom = torch.where(denom != 0, denom, torch.ones_like(denom))
        alphas = grads_2 / denom

        weights = (alphas * F.relu(grads)).sum(dim=(1, 2))  # (C,)
        cam = F.relu((weights[:, None, None] * A).sum(dim=0))  # (H, W)

        cam = cam.cpu().numpy()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam, class_idx


def overlay_heatmap(cam: np.ndarray, original_image: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """original_image: HxWx3 uint8 RGB. cam: HcxWc float32 in [0,1] (any size, will be resized)."""
    h, w = original_image.shape[:2]
    cam_resized = cv2.resize(cam, (w, h))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = (alpha * heatmap + (1 - alpha) * original_image).astype(np.uint8)
    return overlay
