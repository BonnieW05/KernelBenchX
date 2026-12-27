import torch

def mean(input_tensor, dim, keepdim=False, dtype=None, out=None):
    """
    Computes the mean value of each row (or over specified dimensions) of the input tensor.

    Args:
        input_tensor (Tensor): The input tensor.
        dim (int or tuple of ints): The dimension or dimensions to reduce.
        keepdim (bool, optional): Whether the output tensor retains the same dimensions as the input tensor.
        dtype (torch.dtype, optional): The desired data type of the returned tensor.
        out (Tensor, optional): The output tensor.

    Returns:
        Tensor: The mean value of the tensor along the specified dimension(s).
    """
    return torch.mean(input_tensor, dim, keepdim=keepdim, dtype=dtype, out=out)

##################################################################################################################################################


import torch
import sys
import os
sys.path.append(os.path.abspath("utils"))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../utils")))
from data_utils import rand_tensor

def test_mean():
    results = {}

    # Test case 1: Basic mean computation over a single dimension
    input_tensor1 = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device='cuda')
    results["test_case_1"] = mean(input_tensor1, dim=0)

    # Test case 2: Mean computation with keepdim=True
    input_tensor2 = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device='cuda')
    results["test_case_2"] = mean(input_tensor2, dim=1, keepdim=True)

    # Test case 3: Mean computation over multiple dimensions
    input_tensor3 = torch.tensor([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]], device='cuda')
    results["test_case_3"] = mean(input_tensor3, dim=(0, 2))

    # Test case 4: Mean computation with dtype specified
    input_tensor4 = torch.tensor([[1, 2], [3, 4]], device='cuda', dtype=torch.int32)
    results["test_case_4"] = mean(input_tensor4, dim=0, dtype=torch.float32)

    for mode in ("standard", "outlier"):
        outs = []
        x2 = rand_tensor((128, 256), dtype=torch.float32, mode=mode, outlier_prob=0.001, outlier_scale=10.0)
        outs.append(mean(x2, dim=0))
        outs.append(mean(x2, dim=1, keepdim=True))
        x3 = rand_tensor((8, 16, 32), dtype=torch.float32, mode=mode, outlier_prob=0.001, outlier_scale=10.0)
        outs.append(mean(x3, dim=(0, 2)))
        results[f"test_random_{mode}"] = outs

    # Exercise the vector path used for timing and a non-power-of-two tail.
    for length in (4096, 4095):
        x = torch.randn(length, device="cuda", dtype=torch.float32)
        results[f"vector_{length}"] = mean(x, dim=0)
    x = torch.randn((8, 16, 32), device="cuda", dtype=torch.float32)
    results["rank3_dim0"] = mean(x, dim=0)

    return results


if __name__ == "__main__":
    test_results = test_mean()
