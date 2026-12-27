import torch
import torch.nn.functional as F

def fused_silu_layer_norm_conv2d(x: torch.Tensor, weight: torch.Tensor, conv_weight: torch.Tensor, conv_bias: torch.Tensor=None, conv_stride: int=1, conv_padding: int=0, conv_dilation: int=1, conv_groups: int=1, ln_eps: float=1e-05) -> torch.Tensor:
    conv_out = F.conv2d(x, conv_weight, bias=conv_bias, stride=conv_stride, padding=conv_padding, dilation=conv_dilation, groups=conv_groups)
    if weight is not None and weight.ndim == 1:
        weight = weight[:, None, None].expand(conv_out.shape[1:])
    normalized_out = F.layer_norm(conv_out, conv_out.shape[1:], weight=weight, eps=ln_eps)
    output = F.silu(normalized_out)
    return output

##################################################################################################################################################


import torch
import torch.nn.functional as F
import sys
import os
sys.path.append(os.path.abspath("utils"))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../utils")))
from data_utils import rand_tensor

# def fused_silu_layer_norm_conv2d(x: torch.Tensor, weight: torch.Tensor, conv_weight: torch.Tensor, conv_bias: torch.Tensor=None, conv_stride: int=1, conv_padding: int=0, conv_dilation: int=1, conv_groups: int=1, ln_eps: float=1e-05) -> torch.Tensor:
#     conv_out = F.conv2d(x, conv_weight, bias=conv_bias, stride=conv_stride, padding=conv_padding, dilation=conv_dilation, groups=conv_groups)
#     normalized_out = F.layer_norm(conv_out, conv_out.shape[1:], eps=ln_eps)
#     output = F.silu(normalized_out)
#     return output

def test_fused_silu_layer_norm_conv2d():
    results = {}
    
    # Test case 1: Basic functionality with default parameters
    x = torch.randn(1, 3, 5, 5, device='cuda')
    conv_weight = torch.randn(6, 3, 3, 3, device='cuda')
    results['test_case_1'] = fused_silu_layer_norm_conv2d(x, None, conv_weight)
    
    # Test case 2: With conv_bias
    conv_bias = torch.randn(6, device='cuda')
    results['test_case_2'] = fused_silu_layer_norm_conv2d(x, None, conv_weight, conv_bias=conv_bias)
    
    # Test case 3: With different stride and padding
    results['test_case_3'] = fused_silu_layer_norm_conv2d(x, None, conv_weight, conv_stride=2, conv_padding=1)
    
    # Test case 4: With different dilation and groups
    results['test_case_4'] = fused_silu_layer_norm_conv2d(x, None, conv_weight, conv_dilation=2, conv_groups=1)

    for mode in ("standard", "outlier"):
        outs = []
        for _ in range(2):
            x = rand_tensor((2, 3, 32, 32), dtype=torch.float32, mode=mode, outlier_prob=0.001, outlier_scale=10.0)
            cw = rand_tensor((8, 3, 3, 3), dtype=torch.float32, mode=mode, outlier_prob=0.001, outlier_scale=10.0)
            cb = rand_tensor((8,), dtype=torch.float32, mode="standard")
            outs.append(fused_silu_layer_norm_conv2d(x, None, cw, conv_bias=cb, conv_padding=1, ln_eps=1e-5))
        results[f"test_random_{mode}"] = outs
    
    scale = torch.arange(1, 7, device=conv_weight.device, dtype=conv_weight.dtype)
    sample = torch.ones(1, 3, 5, 5, device=scale.device)
    results["weighted"] = fused_silu_layer_norm_conv2d(sample, scale, conv_weight)
    return results


if __name__ == "__main__":
    test_results = test_fused_silu_layer_norm_conv2d()
