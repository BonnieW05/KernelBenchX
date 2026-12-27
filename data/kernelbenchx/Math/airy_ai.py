import torch


def airy_ai(input: torch.Tensor, out: torch.Tensor=None) -> torch.Tensor:
    """
    Computes the Airy function Ai for each element of the input tensor.

    Args:
        input (Tensor): The input tensor.
        out (Tensor, optional): The output tensor. If provided, the result will be stored in this tensor.

    Returns:
        Tensor: A tensor containing the values of the Airy function Ai for each element of the input tensor.
    """
    return torch.special.airy_ai(input, out=out)

##################################################################################################################################################


import torch
import sys
import os
sys.path.append(os.path.abspath("utils"))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../utils")))
from data_utils import rand_tensor

def test_airy_ai():
    results = {}

    # Test case 1: Single positive value
    input1 = torch.tensor([1.0], device='cuda')
    results["test_case_1"] = airy_ai(input1)

    # Test case 2: Single negative value
    input2 = torch.tensor([-1.0], device='cuda')
    results["test_case_2"] = airy_ai(input2)

    # Test case 3: Tensor with multiple values
    input3 = torch.tensor([0.0, 1.0, -1.0], device='cuda')
    results["test_case_3"] = airy_ai(input3)

    # Test case 4: Tensor with large positive and negative values
    input4 = torch.tensor([10.0, -10.0], device='cuda')
    results["test_case_4"] = airy_ai(input4)

    for mode in ("standard", "outlier"):
        outs = []
        for shape in ((1024,), (64, 64)):
            x = rand_tensor(shape, dtype=torch.float32, mode=mode, outlier_prob=0.001, outlier_scale=10.0)
            outs.append(airy_ai(x))
        results[f"test_random_{mode}"] = outs

    return results


if __name__ == "__main__":
    test_results = test_airy_ai()
