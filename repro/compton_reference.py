"""ComptonNet-style reconstruction using the architecture described by Sato et al.

The shared event MLP, global max pooling and five transposed convolutions
follow the ComptonNet baseline in Sato et al., ApJ 999:231 (2026), Fig. 2(b)
and Appendix (https://doi.org/10.3847/1538-4357/ae422f). This is an independent
architecture adaptation, not author code or the original ICASSP baseline.
"""
import torch
from torch import nn
from torch.nn import functional as F


class ComptonNetReference(nn.Module):
    """Decode a bag of detector-event features into a unit-mass image.

    By default, accepts the repository's eight coincidence-event features
    rather than the 16 features from the authors' four detector segments.
    This paired-event dataset cannot instantiate the all-event or event-class
    pipelines of the original 2024 paper. Optional masks mark valid event
    rows when a batch contains variable-length bags.
    """

    def __init__(self, shape=(81, 81), event_features=8):
        super().__init__()
        if len(shape) != 2 or any(not isinstance(n, int) or n < 1 for n in shape):
            raise ValueError("shape must contain two positive grid dimensions")
        if not isinstance(event_features, int) or event_features < 1:
            raise ValueError("event_features must be a positive integer")
        self.shape = tuple(shape)
        self.event_features = event_features
        # The authors describe five decoder stages, but do not fully specify
        # their channel widths here. The seed grid, channel schedule, center
        # crop and normalized output are choices for this adaptation.
        self.seed_shape = tuple((n + 31) // 32 for n in self.shape)
        self.event_encoder = nn.Sequential(
            nn.Linear(event_features, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU()
        )
        self.image_seed = nn.Linear(128, 128 * self.seed_shape[0] * self.seed_shape[1])
        widths = (128, 64, 48, 32, 16, 1)
        layers = []
        for input_width, output_width in zip(widths, widths[1:]):
            layers.append(nn.ConvTranspose2d(input_width, output_width, 4, stride=2, padding=1))
            if output_width != 1:
                layers.append(nn.ReLU())
        self.image_decoder = nn.Sequential(*layers)

    def forward(self, events, event_mask=None):
        if events.ndim != 3 or events.shape[-1] != self.event_features or not events.shape[1]:
            raise ValueError(f"events must have shape [B, N, {self.event_features}] with N > 0")
        if event_mask is not None:
            if (event_mask.dtype != torch.bool or event_mask.shape != events.shape[:2]
                    or event_mask.device != events.device):
                raise ValueError("event_mask must be a boolean [B, N] tensor on the event device")
            if not event_mask.any(dim=1).all():
                raise ValueError("each event bag must contain at least one valid event")
            events = events.masked_fill(~event_mask.unsqueeze(-1), 0)
        encoded = self.event_encoder(events)
        if event_mask is not None:
            encoded = encoded.masked_fill(~event_mask.unsqueeze(-1), -torch.inf)
        pooled = encoded.amax(dim=1)
        seed = F.relu(self.image_seed(pooled)).reshape(events.shape[0], 128, *self.seed_shape)
        logits = self.image_decoder(seed)
        height, width = self.shape
        y = (logits.shape[-2] - height) // 2
        x = (logits.shape[-1] - width) // 2
        # A spatial softmax ensures nonnegative unit-mass images, including
        # when the output grid is odd-sized or not a multiple of 32.
        logits = logits[..., y:y + height, x:x + width]
        return logits.flatten(2).softmax(dim=-1).reshape_as(logits)
