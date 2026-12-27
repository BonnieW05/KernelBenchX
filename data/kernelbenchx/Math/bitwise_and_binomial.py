import torch
import torch.nn.functional as F

def bitwise_and_binomial(input: torch.Tensor, other: torch.Tensor, total_count: torch.Tensor, probs: torch.Tensor=None, logits: torch.Tensor=None) -> torch.Tensor:
    """
    Multiply a Binomial sample by the elementwise bitwise AND of two tensors.
    
    Arguments:
    - input (Tensor): The first input tensor of integral or Boolean type.
    - other (Tensor): The second input tensor of integral or Boolean type.
    - total_count (Tensor): Number of Bernoulli trials, must be broadcastable with `probs` or `logits`.
    - probs (Tensor, optional): Event probabilities. Only one of `probs` or `logits` should be provided.
    - logits (Tensor, optional): Event log-odds.
    
    Returns:
    - Tensor: The sampled counts scaled by (input & other).
    """
    mask = torch.bitwise_and(input, other)
    dist = torch.distributions.Binomial(total_count=total_count, probs=probs, logits=logits)
    return dist.sample() * mask

##################################################################################################################################################


import torch
import torch.nn.functional as F
import sys
import os
sys.path.append(os.path.abspath("utils"))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../utils")))
from data_utils import rand_int, rand_tensor

def test_bitwise_and_binomial():
    results = {}

    # Test case 1: Using `probs`
    input_tensor = torch.tensor([1, 0, 1, 0], dtype=torch.int32, device='cuda')
    other_tensor = torch.tensor([1, 1, 0, 0], dtype=torch.int32, device='cuda')
    total_count = torch.tensor([5, 5, 5, 5], dtype=torch.float32, device='cuda')
    probs = torch.tensor([0.5, 0.5, 0.5, 0.5], dtype=torch.float32, device='cuda')
    results["test_case_1"] = bitwise_and_binomial(input_tensor, other_tensor, total_count, probs=probs)

    # Test case 2: Using `logits`
    logits = torch.tensor([0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device='cuda')
    results["test_case_2"] = bitwise_and_binomial(input_tensor, other_tensor, total_count, logits=logits)

    # Test case 3: Different `total_count` with `probs`
    total_count_diff = torch.tensor([10, 10, 10, 10], dtype=torch.float32, device='cuda')
    results["test_case_3"] = bitwise_and_binomial(input_tensor, other_tensor, total_count_diff, probs=probs)

    # Test case 4: Different `total_count` with `logits`
    results["test_case_4"] = bitwise_and_binomial(input_tensor, other_tensor, total_count_diff, logits=logits)

    for mode in ("standard", "outlier"):
        outs = []
        x = rand_int((256,), low=0, high=256, dtype=torch.int32)
        y = rand_int((256,), low=0, high=256, dtype=torch.int32)
        total = torch.full((256,), 10.0, device="cuda", dtype=torch.float32)
        probs = torch.sigmoid(rand_tensor((256,), dtype=torch.float32, mode=mode, outlier_prob=0.001, outlier_scale=10.0)).clamp(1e-3, 1.0 - 1e-3)
        logits = rand_tensor((256,), dtype=torch.float32, mode=mode, outlier_prob=0.001, outlier_scale=10.0).clamp(-10.0, 10.0)
        outs.append(bitwise_and_binomial(x, y, total, probs=probs))
        outs.append(bitwise_and_binomial(x, y, total, logits=logits))
        results[f"test_random_{mode}"] = outs

    # Deterministic counts distinguish scaling from changing the trial count.
    masks = torch.tensor([0, 1, 2, 3], device="cuda", dtype=torch.int32)
    results["scaled_counts"] = bitwise_and_binomial(
        masks, torch.full_like(masks, 3), total_count, probs=torch.ones_like(total_count)
    )
    return results


if __name__ == "__main__":
    test_results = test_bitwise_and_binomial()
