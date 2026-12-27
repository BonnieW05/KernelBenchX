import torch
import torch.nn.functional as F

def fused_cross_entropy_log_softmax(input: torch.Tensor, target: torch.Tensor, dim: int=1, weight: torch.Tensor=None, ignore_index: int=-100, reduction: str='mean', label_smoothing: float=0.0) -> torch.Tensor:
    """
    Computes the cross entropy loss with log softmax applied to the input logits.
    
    Args:
        input (Tensor): Input tensor of logits, where softmax will be computed along `dim`.
        target (Tensor): Ground truth class indices or probabilities.
        dim (int, optional): Class axis. Index targets omit this axis; probability targets match input. Default is 1.
        weight (Tensor, optional): Manual rescaling weight for each class.
        ignore_index (int, optional): Specifies a target value that is ignored and does not contribute to the input gradient. Default: -100.
        reduction (str, optional): Specifies the reduction to apply to the output: 'none' | 'mean' | 'sum'. Default: 'mean'.
        label_smoothing (float, optional): Specifies the amount of smoothing to be applied, where 0.0 means no smoothing. Default: 0.0.

    Returns:
        Tensor: The computed loss.
    """
    # cross_entropy already applies log_softmax along the class axis.
    axis = 0 if input.ndim == 1 else 1
    if dim != axis:
        if target.shape == input.shape:
            target = target.movedim(dim, axis)
        input = input.movedim(dim, axis)
    return F.cross_entropy(input, target, weight=weight, ignore_index=ignore_index,
                           reduction=reduction, label_smoothing=label_smoothing)

##################################################################################################################################################


import torch
import torch.nn.functional as F
import sys
import os
sys.path.append(os.path.abspath("utils"))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../utils")))
from data_utils import rand_tensor, rand_int

def test_fused_cross_entropy_log_softmax():
    results = {}
    
    # Test case 1: Basic test with default parameters
    input = torch.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], device='cuda')
    target = torch.tensor([2, 1], device='cuda')
    results["test_case_1"] = fused_cross_entropy_log_softmax(input, target)
    
    # Test case 2: Test with label smoothing
    input = torch.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], device='cuda')
    target = torch.tensor([2, 1], device='cuda')
    results["test_case_2"] = fused_cross_entropy_log_softmax(input, target, label_smoothing=0.1)
    
    # Test case 3: Test with weight
    input = torch.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], device='cuda')
    target = torch.tensor([2, 1], device='cuda')
    weight = torch.tensor([1.0, 0.5, 2.0], device='cuda')
    results["test_case_3"] = fused_cross_entropy_log_softmax(input, target, weight=weight)
    
    # Test case 4: Test with sum reduction
    input = torch.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], device='cuda')
    target = torch.tensor([2, 1], device='cuda')
    results["test_case_4"] = fused_cross_entropy_log_softmax(input, target, reduction='sum')

    for mode in ("standard", "outlier"):
        outs = []
        for _ in range(3):
            bsz, c = 64, 100
            logits = rand_tensor((bsz, c), dtype=torch.float32, mode=mode, outlier_prob=0.001, outlier_scale=10.0)
            tgt = rand_int((bsz,), low=0, high=c, dtype=torch.int64)
            outs.append(fused_cross_entropy_log_softmax(logits, tgt, reduction="mean", label_smoothing=0.1))
        results[f"test_random_{mode}"] = outs
    
    logits = torch.tensor([[0., 2., 1.], [1., 0., 3.]], device="cuda")
    labels = torch.tensor([1, 2], device="cuda")
    results["classes_first"] = fused_cross_entropy_log_softmax(logits.T, labels, dim=0)
    results["classes_last"] = fused_cross_entropy_log_softmax(
        logits.unsqueeze(0), labels.unsqueeze(0), dim=-1, reduction="none"
    )
    return results


if __name__ == "__main__":
    test_results = test_fused_cross_entropy_log_softmax()
