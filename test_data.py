from fused_ssim import fused_ssim_map
import torch
import torch.nn as nn
from safetensors.torch import save_file

B, CH, H, W = 1, 3, 1440, 1920

with torch.no_grad():
  img1 = nn.Parameter(torch.rand([B, CH, H, W], device="cuda"))
  img2 = torch.rand([B, CH, H, W], device="cuda")

  ssim_map= fused_ssim_map(img1, img2)

  save_file({
    "img1": img1,
    "img2": img2,
    "ssim_map": ssim_map,
  }, "ssim_test_data.safetensors")
