"""Depth estimation model using MiDaS (local weights)."""

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import Compose

from .midas.midas_net_custom import MidasNet_small
from .midas.transforms import Resize, NormalizeImage, PrepareForNet

WEIGHTS_DIR = Path(__file__).parent.parent / "weights"
WEIGHTS_FILE = WEIGHTS_DIR / "midas_v21_small_256.pt"
WEIGHTS_URL = (
    "https://github.com/isl-org/MiDaS/releases/download/v2_1/midas_v21_small_256.pt"
)


def _ensure_weights() -> Path:
    """Download model weights if not present."""
    if not WEIGHTS_FILE.exists():
        import urllib.request

        WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(WEIGHTS_URL, str(WEIGHTS_FILE))
    return WEIGHTS_FILE


class DepthEstimator:
    """Wrapper around MiDaS depth estimation model (small variant)."""

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        weights_path = _ensure_weights()

        self.model = MidasNet_small(
            str(weights_path),
            features=64,
            backbone="efficientnet_lite3",
            exportable=True,
            non_negative=True,
            blocks={"expand": True},
        )
        self.model.to(self.device)
        self.model.eval()

        self.transform = Compose([
            Resize(
                256,
                256,
                resize_target=None,
                keep_aspect_ratio=True,
                ensure_multiple_of=32,
                resize_method="upper_bound",
                image_interpolation_method=cv2.INTER_CUBIC,
            ),
            NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            PrepareForNet(),
        ])

    @torch.no_grad()
    def estimate_depth(self, image: Image.Image) -> Image.Image:
        """Estimate depth from a single RGB image.

        Args:
            image: PIL Image in RGB mode.

        Returns:
            Depth map as a PIL Image (colorized).
        """
        img_np = np.array(image) / 255.0  # Normalize to [0, 1]
        orig_h, orig_w = img_np.shape[:2]
        sample = {"image": img_np}
        sample = self.transform(sample)
        input_batch = torch.from_numpy(sample["image"]).unsqueeze(0).to(self.device)

        prediction = self.model(input_batch)

        # Interpolate to original size
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=(orig_h, orig_w),
            mode="bicubic",
            align_corners=False,
        ).squeeze()

        depth_np = prediction.cpu().numpy()

        # Normalize to 0-255
        depth_min = depth_np.min()
        depth_max = depth_np.max()
        if depth_max - depth_min > 0:
            depth_normalized = (depth_np - depth_min) / (depth_max - depth_min)
        else:
            depth_normalized = np.zeros_like(depth_np)

        # Apply colormap (inferno-like) for better visualization
        depth_colored = self._apply_colormap(depth_normalized)
        return Image.fromarray(depth_colored)

    def _apply_colormap(self, depth: np.ndarray) -> np.ndarray:
        """Apply a perceptually uniform colormap (inferno) to depth map."""
        colors = np.array([
            [0, 0, 4],
            [40, 11, 84],
            [101, 21, 110],
            [159, 42, 99],
            [212, 72, 66],
            [245, 125, 21],
            [250, 193, 39],
            [252, 255, 164],
        ], dtype=np.float32)

        # Interpolate
        depth_flat = depth.flatten()
        indices = depth_flat * (len(colors) - 1)
        lower = np.floor(indices).astype(int)
        upper = np.clip(lower + 1, 0, len(colors) - 1)
        frac = indices - lower

        result = (
            colors[lower] * (1 - frac[:, np.newaxis])
            + colors[upper] * frac[:, np.newaxis]
        )
        result = np.clip(result, 0, 255).astype(np.uint8)
        return result.reshape(depth.shape[0], depth.shape[1], 3)


# Singleton instance (lazy loaded)
_estimator = None


def get_estimator() -> DepthEstimator:
    """Get or create the singleton depth estimator."""
    global _estimator
    if _estimator is None:
        _estimator = DepthEstimator()
    return _estimator
