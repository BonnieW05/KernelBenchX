import torch
import torch.nn.functional as F

def fused_cross_entropy_softmax_layernorm(logits, targets, normalized_shape, weight=None, ignore_index=-100, reduction='mean', label_smoothing=0.0, eps=1e-05, *, out=None):
    loss = torch.nn.functional.cross_entropy(logits, targets, weight=weight, ignore_index=ignore_index, reduction=reduction, label_smoothing=label_smoothing)
    probabilities = torch.nn.functional.softmax(logits, dim=-1)
    shape = (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
    output = F.layer_norm(probabilities, shape, eps=eps)
    if out is not None:
        out.copy_(output)
        return (loss, out)
    return (loss, output)

##################################################################################################################################################


import torch
import torch.nn.functional as F
import sys
import os
sys.path.append(os.path.abspath("utils"))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../utils")))
from data_utils import rand_tensor, rand_int

def test_fused_cross_entropy_softmax_layernorm():
    results = {}

    # Test case 1: Basic functionality with default parameters
    logits = torch.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], device='cuda')
    targets = torch.tensor([2, 1], device='cuda')
    normalized_shape = 3
    loss, output = fused_cross_entropy_softmax_layernorm(logits, targets, normalized_shape)
    results["test_case_1"] = (loss.item(), output.cpu().numpy())

    # Test case 2: With weight parameter
    weight = torch.tensor([0.1, 0.2, 0.3], device='cuda')
    loss, output = fused_cross_entropy_softmax_layernorm(logits, targets, normalized_shape, weight=weight)
    results["test_case_2"] = (loss.item(), output.cpu().numpy())

    # Test case 3: With ignore_index parameter
    targets_ignore = torch.tensor([2, -100], device='cuda')
    loss, output = fused_cross_entropy_softmax_layernorm(logits, targets_ignore, normalized_shape, ignore_index=-100)
    results["test_case_3"] = (loss.item(), output.cpu().numpy())

    # Test case 4: With label_smoothing parameter
    loss, output = fused_cross_entropy_softmax_layernorm(logits, targets, normalized_shape, label_smoothing=0.1)
    results["test_case_4"] = (loss.item(), output.cpu().numpy())

    for mode in ("standard", "outlier"):
        outs = []
        for _ in range(2):
            bsz, c = 32, 128
            l = rand_tensor((bsz, c), dtype=torch.float32, mode=mode, outlier_prob=0.001, outlier_scale=10.0)
            t = rand_int((bsz,), low=0, high=c, dtype=torch.int64)
            out = torch.empty((bsz, c), device="cuda", dtype=torch.float32)
            loss, value = fused_cross_entropy_softmax_layernorm(l, t, c, label_smoothing=0.1, out=out)
            outs.append((loss, value, out.clone(), value.data_ptr() == out.data_ptr()))
        results[f"test_random_{mode}"] = outs

    logits = torch.tensor([[1., 2., 3.], [3., 1., 0.]], device="cuda")
    labels = torch.tensor([1, 0], device="cuda")
    for key, shape in (("list", [3]), ("tuple", (3,)), ("size", torch.Size([3]))):
        results[key] = fused_cross_entropy_softmax_layernorm(logits, labels, shape)
    return results


if __name__ == "__main__":
    test_results = test_fused_cross_entropy_softmax_layernorm()
