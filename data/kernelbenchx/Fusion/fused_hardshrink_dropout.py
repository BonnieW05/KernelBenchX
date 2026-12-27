import torch
import torch.nn.functional as F

def fused_hardshrink_dropout(input: torch.Tensor, p: float=0.5, training: bool=True, inplace: bool=False, lambd: float=0.5) -> torch.Tensor:
    """
    Applies a fused operation consisting of dropout followed by hard shrinkage on the input tensor.

    Args:
        input (Tensor): The input tensor.
        p (float, optional): Probability of an element to be zeroed in dropout. Default is 0.5.
        training (bool, optional): Apply dropout if True. Default is True.
        inplace (bool, optional): If set to True, dropout will be applied in-place. Default is False.
        lambd (float, optional): The lambda parameter for the hard shrinkage function. Default is 0.5.

    Returns:
        Tensor: Result after applying dropout and then hard shrinkage on the input.
    """
    if training:
        input = F.dropout(input, p=p, training=training, inplace=inplace)
    return F.hardshrink(input, lambd)

##################################################################################################################################################


import torch
import torch.nn.functional as F
import sys
import os
sys.path.append(os.path.abspath("utils"))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../utils")))
from data_utils import rand_tensor

# def fused_hardshrink_dropout(input: torch.Tensor, p: float=0.5, training: bool=True, inplace: bool=False, lambd: float=0.5) -> torch.Tensor:
#     """
#     Applies a fused operation consisting of dropout followed by hard shrinkage on the input tensor.

#     Args:
#         input (Tensor): The input tensor.
#         p (float, optional): Probability of an element to be zeroed in dropout. Default is 0.5.
#         training (bool, optional): Apply dropout if True. Default is True.
#         inplace (bool, optional): If set to True, dropout will be applied in-place. Default is False.
#         lambd (float, optional): The lambda parameter for the hard shrinkage function. Default is 0.5.

#     Returns:
#         Tensor: Result after applying dropout and then hard shrinkage on the input.
#     """
#     if training:
#         input = F.dropout(input, p=p, training=training, inplace=inplace)
#     return F.hardshrink(input, lambd)

def test_fused_hardshrink_dropout():
    results = {}
    
    # Test case 1: Default parameters
    input_tensor = torch.randn(5, 5).cuda()
    results["test_case_1"] = fused_hardshrink_dropout(input_tensor)
    
    # Test case 2: Dropout with p=0.3
    input_tensor = torch.randn(5, 5).cuda()
    results["test_case_2"] = fused_hardshrink_dropout(input_tensor, p=0.3)
    
    # Test case 3: Dropout with training=False
    input_tensor = torch.randn(5, 5).cuda()
    results["test_case_3"] = fused_hardshrink_dropout(input_tensor, training=False)
    
    # Test case 4: Hard shrinkage with lambd=0.7
    input_tensor = torch.randn(5, 5).cuda()
    results["test_case_4"] = fused_hardshrink_dropout(input_tensor, lambd=0.7)

    for mode in ("standard", "outlier"):
        outs = []
        for training in (False, True):
            x = rand_tensor((256, 256), dtype=torch.float32, mode=mode, outlier_prob=0.001, outlier_scale=10.0)
            outs.append(fused_hardshrink_dropout(x, p=0.1, training=training, inplace=False, lambd=0.5))
        results[f"test_random_{mode}"] = outs
    
    # Exercise the vector path used for timing and a non-power-of-two tail.
    for length in (4096, 4095):
        x = torch.randn(length, device="cuda", dtype=torch.float32)
        results[f"vector_{length}"] = fused_hardshrink_dropout(x, p=0.5, training=True, inplace=False, lambd=0.5)

    buf = torch.ones(32, device="cuda")
    results["inplace"] = fused_hardshrink_dropout(buf, p=1.0, training=True, inplace=True)
    results["updated_input"] = buf.clone()
    return results


if __name__ == "__main__":
    test_results = test_fused_hardshrink_dropout()
