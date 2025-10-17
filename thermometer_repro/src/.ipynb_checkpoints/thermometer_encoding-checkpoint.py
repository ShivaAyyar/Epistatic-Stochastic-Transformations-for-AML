""" NOTE: ALL CODE WRITTEN WITH ChatGPT
thermometer_encoding.py
-----------------------
Implements thermometer encoding used in:
    "Thermometer Encoding: One Hot Way to Resist Adversarial Examples"
    (Buckman et al., 2018)

Each scalar pixel value x in [0,1] is represented as a vector of length `levels`,
where the first k entries are 1 if x >= k/levels.

For example (levels=5):
    x = 0.6  -->  [1, 1, 1, 0, 0]
"""

import torch


def thermometer_encode(x: torch.Tensor, levels: int = 10) -> torch.Tensor:
    """
    Apply thermometer encoding to a tensor of normalized inputs in [0,1].

    Args:
        x: Tensor of shape [B, C, H, W] with pixel values in [0,1].
        levels: Number of discretization levels (e.g., 10).

    Returns:
        Encoded tensor of shape [B, C * levels, H, W].
    """
    if torch.any(x < 0) or torch.any(x > 1):
        raise ValueError("Input to thermometer_encode must be in [0,1].")

    device = x.device
    # Compute thresholds for each level
    thresholds = torch.linspace(0, 1, steps=levels, device=device).view(1, 1, levels, 1, 1)
    # Expand x to match levels dimension
    x_expanded = x.unsqueeze(2)  # [B, C, 1, H, W]
    encoded = (x_expanded >= thresholds).float()  # [B, C, L, H, W]
    encoded = encoded.view(x.size(0), x.size(1) * levels, x.size(2), x.size(3))
    return encoded


def decode_thermometer(x_encoded: torch.Tensor, levels: int = 10) -> torch.Tensor:
    """
    Reverse thermometer encoding approximately by averaging across levels.

    Args:
        x_encoded: Tensor [B, C*levels, H, W].
        levels: Number of encoding levels.

    Returns:
        Approximate decoded tensor in [0,1].
    """
    B, C_times_L, H, W = x_encoded.shape
    C = C_times_L // levels
    x_encoded = x_encoded.view(B, C, levels, H, W)
    # Compute mean intensity from cumulative 1s
    decoded = x_encoded.sum(dim=2).float() / levels
    return decoded


def encode_to_onehot(x: torch.Tensor, levels: int = 10) -> torch.Tensor:
    """
    One-hot encode pixel values by discretizing into `levels` bins.
    Each pixel is represented by a one-hot vector of length `levels`.

    For example (levels=5):
        x = 0.6 → bin=3 → [0, 0, 1, 0, 0]
    """
    bins = torch.linspace(0, 1, steps=levels + 1, device=x.device)
    idx = torch.bucketize(x, bins) - 1  # [B,C,H,W] integer indices
    onehot = torch.nn.functional.one_hot(idx, num_classes=levels).permute(0, 1, 4, 2, 3).float()
    return onehot.view(x.size(0), x.size(1) * levels, x.size(2), x.size(3))


def onehot_to_flat(onehot: torch.Tensor, levels: int = 10) -> torch.Tensor:
    """
    Convert one-hot encoded tensor back to approximate pixel values in [0,1].
    """
    B, C_times_L, H, W = onehot.shape
    C = C_times_L // levels
    onehot = onehot.view(B, C, levels, H, W)
    weights = torch.linspace(0, 1, steps=levels, device=onehot.device)
    decoded = (onehot * weights.view(1, 1, levels, 1, 1)).sum(dim=2)
    return decoded


def allowed_buckets_mask(x: torch.Tensor, levels: int, eps: float):
    """
    For DGA and LS-PGA attacks:
    Return a mask of which thermometer buckets are within ±ε of the true pixel value.
    """
    B, C, H, W = x.shape
    device = x.device
    bucket_vals = torch.linspace(0, 1, steps=levels, device=device)
    lower = (x - eps).clamp(0, 1)
    upper = (x + eps).clamp(0, 1)
    allowed = (bucket_vals.view(1, 1, 1, 1, levels) >= lower.unsqueeze(-1)) & (
        bucket_vals.view(1, 1, 1, 1, levels) <= upper.unsqueeze(-1)
    )
    return allowed.float()  # shape [B,C,H,W,L]
