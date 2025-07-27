from fused_ssim import fused_ssim_map
import ssim_map
import torch
import torch.nn as nn

B, CH, H, W = 1, 3, 1440, 1920

with torch.no_grad():
  img1 = nn.Parameter(torch.rand([B, CH, H, W], device="cuda"))
  img2 = torch.rand([B, CH, H, W], device="cuda")

  ssim_map_result = ssim_map.ssim_map(img1, img2)
  fused_ssim_map_result = fused_ssim_map(img1, img2)

  print(torch.allclose(ssim_map_result, fused_ssim_map_result))
