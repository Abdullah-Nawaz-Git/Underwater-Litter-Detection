"""Small image-conditioned RGB correction in front of YOLOv8n."""

import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.tasks import DetectionModel

# Fixed before running the experiments. Tanh keeps gains and contrast positive.
GAIN_LIMIT = 0.30
BRIGHTNESS_LIMIT = 0.10
CONTRAST_LIMIT = 0.25


class ColorCorrection(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(24, 5)
        # The initial gains and contrast are one, and brightness is zero.
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def adjustments(self, images):
        thumbnail = F.interpolate(images, size=(64, 64), mode="bilinear", align_corners=False)
        values = torch.tanh(self.head(self.features(thumbnail).flatten(1)))
        gains = 1 + GAIN_LIMIT * values[:, :3]
        brightness = BRIGHTNESS_LIMIT * values[:, 3:4]
        contrast = 1 + CONTRAST_LIMIT * values[:, 4:5]
        return gains, brightness, contrast

    def forward(self, images):
        gains, brightness, contrast = self.adjustments(images)
        # One global adjustment per image. This does not move any pixels or boxes.
        return ((images * gains[:, :, None, None] - 0.5) * contrast[:, :, None, None]
                + 0.5 + brightness[:, :, None, None]).clamp(0, 1)


class CorrectionDetector(DetectionModel):
    def __init__(self, cfg, nc, ch, verbose):
        super().__init__(cfg=cfg, nc=nc, ch=ch, verbose=verbose)
        # Keep the detector initialization and RNG stream matched to the baselines.
        with torch.random.fork_rng(devices=[]):
            self.correction = ColorCorrection()

    def predict(self, x, profile=False, visualize=False, augment=False, embed=None):
        # Ultralytics probes the detector stride during construction, before
        # the correction module has been initialized.
        if hasattr(self, "correction"):
            x = self.correction(x)
        return super().predict(x, profile, visualize, augment, embed)
