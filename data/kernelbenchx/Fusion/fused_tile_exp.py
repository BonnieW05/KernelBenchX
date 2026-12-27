import torch

def fused_tile_exp(input, dims, *, out=None):
    """
    Performs a fused operation combining tiling (repeating elements) and the exponential function.

    Args:
        input (Tensor): The input tensor whose elements are to be repeated and exponentiated.
        dims (tuple of int): The number of repetitions for each dimension. If `dims` has fewer dimensions
                              than `input`, ones are prepended to `dims` until all dimensions are specified.
        out (Tensor, optional): Output tensor. Ignored if `None`. Default: `None`.

    Returns:
        Tensor: The resulting tensor after tiling and applying the exponential function.
    """
    tiled_tensor = torch.tile(input, dims)
    result = torch.exp(tiled_tensor)
    if out is not None:
        out.copy_(result)
        return out
    return result

##################################################################################################################################################


import torch
import sys
import os
sys.path.append(os.path.abspath("utils"))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../utils")))
from data_utils import rand_tensor

def test_fused_tile_exp():
    results = {}

    # Test case 1: Basic functionality
    input1 = torch.tensor([1.0, 2.0, 3.0], device='cuda')
    dims1 = (2,)
    results["test_case_1"] = fused_tile_exp(input1, dims1)

    # Test case 2: Tiling with multiple dimensions
    input2 = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device='cuda')
    dims2 = (2, 3)
    results["test_case_2"] = fused_tile_exp(input2, dims2)

    # Test case 3: Tiling with fewer dimensions specified
    input3 = torch.tensor([1.0, 2.0, 3.0], device='cuda')
    dims3 = (2,)
    results["test_case_3"] = fused_tile_exp(input3, dims3)

    # Test case 4: Using the out parameter
    input4 = torch.tensor([1.0, 2.0, 3.0], device='cuda')
    dims4 = (2,)
    out_tensor = torch.empty(6, device='cuda')
    results["test_case_4"] = fused_tile_exp(input4, dims4, out=out_tensor)
    results["buffer_4"] = out_tensor.clone()
    results["alias_4"] = results["test_case_4"].data_ptr() == out_tensor.data_ptr()

    for mode in ("standard", "outlier"):
        outs = []
        for _ in range(2):
            x1 = rand_tensor((256,), dtype=torch.float32, mode=mode, outlier_prob=0.001, outlier_scale=10.0)
            outs.append(fused_tile_exp(x1, (2,)))
        for _ in range(2):
            x2 = rand_tensor((32, 32), dtype=torch.float32, mode=mode, outlier_prob=0.001, outlier_scale=10.0)
            outs.append(fused_tile_exp(x2, (2,)))
        results[f"test_random_{mode}"] = outs

    return results


if __name__ == "__main__":
    test_results = test_fused_tile_exp()
