import numpy as np
from PIL import Image
import torch

from config import *

def set_random_seed(seed: int = 42):
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return torch.Generator("cpu").manual_seed(seed)

def calculate_positive_ratio(tensor: torch.Tensor) -> torch.Tensor:
    """Calculate the ratio of positive values in the tensor."""
    return (tensor > 0).float().mean()

def channel_mean_shift(z_T: torch.Tensor, target_shift: float = 0.11) -> torch.Tensor:
    """
    Apply channel mean shift for color guidance.
    For channels 1 and 2, gradually shift the values until the target positive ratio is reached.
    """
    if target_shift == 0:
        return z_T.clone()
    z_T_star = z_T.clone().float()
    for c in [1, 2]:
        channel = z_T[:, c, :, :]
        initial_ratio = calculate_positive_ratio(channel)
        target_ratio = min(initial_ratio.item() + target_shift, 0.999)
        z_T_star[:, c, :, :] = channel - torch.quantile(channel.flatten().float(), 1 - target_ratio)
    return z_T_star.to(z_T.dtype)

def create_2d_gaussian(height, width, std_dev, device, center_x=0, center_y=0):
    """
    Create a 2D Gaussian distribution where the center (center_x, center_y) is 1 and the periphery gradually decays towards 0.
    Coordinates are normalized in the range [-1, 1] using the specified standard deviation (std_dev).
    Returns a tensor with shape (1, 1, height, width).
    """
    y = torch.linspace(-1, 1, height, device=device)
    x = torch.linspace(-1, 1, width, device=device)
    y_grid, x_grid = torch.meshgrid(y, x, indexing="ij")

    x_grid = x_grid - center_x
    y_grid = y_grid - center_y

    gaussian = torch.exp(-((x_grid ** 2 + y_grid ** 2) / (2 * std_dev ** 2)))

    gaussian = gaussian.unsqueeze(0).unsqueeze(0)
    return gaussian

def size_aware_shift(sigma: float) -> float:
    """
    Interpolate best shift strength from our table of best shifts at sigmas.
    """
    return np.interp(sigma, SA_SIGMAS, SA_BEST_SHIFTS)

def tkg_noise(latents: torch.Tensor, sigma: float = 0.5, shift = 0.07, center = (0.0, 0.0)):
    """
    Apply noise processing to the latent.
    """
    z_T_star = channel_mean_shift(latents, shift)
    mask = create_2d_gaussian(latents.shape[2], latents.shape[3], sigma, latents.device, *center)
    mask = mask.expand(-1, latents.shape[1], -1, -1)
    mask = mask.to(latents.dtype)
    latents = mask * latents + (1 - mask) * z_T_star
    return latents
