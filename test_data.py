from fused_ssim import FusedSSIMMap
import torch
import torch.nn as nn
from safetensors.torch import save_file

B, CH, H, W = 5, 3, 1080, 1920

with torch.no_grad():
  img1 = nn.Parameter(torch.rand([B, CH, H, W], device="cuda"))
  img2 = torch.rand([B, CH, H, W], device="cuda")

  ssim_val= FusedSSIMMap.apply(img1, img2)

  save_file({
    "img1": img1,
    "img2": img2,
    "ssim_val": ssim_val,
  }, "ssim_test_data.safetensors")
