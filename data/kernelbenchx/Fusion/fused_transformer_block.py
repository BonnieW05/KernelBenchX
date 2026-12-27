import torch
import torch.nn.functional as F

def fused_transformer_block(input, weight1, weight2, residual, dropout_p=0.1, eps=1e-05, *, out=None):
    """
    Performs a sequence of operations commonly used in transformer models.

    Arguments:
    - input (Tensor): Input tensor of shape (*, N, D_in), where * denotes any number of batch dimensions.
    - weight1 (Tensor): Weight matrix of shape (D_in, D_k).
    - weight2 (Tensor): Weight matrix of shape (D_k, D_out).
    - residual (Tensor): Residual tensor to be added before layer normalization, must be broadcastable to the shape of Z_4.
    - dropout_p (float, optional): Probability of an element to be zeroed in the dropout layer. Default: 0.1.
    - eps (float, optional): A value added to the denominator for numerical stability in layer normalization. Default: 1e-5.
    - out (Tensor, optional): Output tensor. Ignored if None. Default: None.

    Returns:
    - Tensor: The output tensor after performing the sequence of operations.
    """
    z1 = input @ weight1
    z2 = F.softmax(z1, dim=-1)
    z3 = F.dropout(z2, p=dropout_p, training=True)
    z4 = z3 @ weight2
    y = F.layer_norm(z4 + residual, normalized_shape=(z4.size(-1),), eps=eps)
    if out is not None:
        out.copy_(y)
        return out
    return y

##################################################################################################################################################


import torch
import torch.nn.functional as F
import sys
import os
sys.path.append(os.path.abspath("utils"))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../utils")))
from data_utils import rand_tensor

def test_fused_transformer_block():
    results = {}

    # Test case 1: Basic functionality test
    input1 = torch.randn(2, 3, 4, device='cuda')
    weight1_1 = torch.randn(4, 5, device='cuda')
    weight2_1 = torch.randn(5, 4, device='cuda')
    residual1 = torch.randn(2, 3, 4, device='cuda')
    results["test_case_1"] = fused_transformer_block(input1, weight1_1, weight2_1, residual1)

    # Test case 2: Different input size
    input2 = torch.randn(1, 5, 6, device='cuda')
    weight1_2 = torch.randn(6, 7, device='cuda')
    weight2_2 = torch.randn(7, 6, device='cuda')
    residual2 = torch.randn(1, 5, 6, device='cuda')
    results["test_case_2"] = fused_transformer_block(input2, weight1_2, weight2_2, residual2)

    # Test case 3: Test with dropout probability set to 0
    input3 = torch.randn(3, 2, 4, device='cuda')
    weight1_3 = torch.randn(4, 5, device='cuda')
    weight2_3 = torch.randn(5, 4, device='cuda')
    residual3 = torch.randn(3, 2, 4, device='cuda')
    results["test_case_3"] = fused_transformer_block(input3, weight1_3, weight2_3, residual3, dropout_p=0.0)

    for mode in ("standard", "outlier"):
        outs = []
        for _ in range(2):
            b, n, d_in, d_k, d_out = 2, 16, 64, 128, 64
            x = rand_tensor((b, n, d_in), dtype=torch.float32, mode=mode, outlier_prob=0.001, outlier_scale=10.0)
            w1 = rand_tensor((d_in, d_k), dtype=torch.float32, mode=mode, outlier_prob=0.001, outlier_scale=10.0)
            w2 = rand_tensor((d_k, d_out), dtype=torch.float32, mode=mode, outlier_prob=0.001, outlier_scale=10.0)
            r = rand_tensor((b, n, d_out), dtype=torch.float32, mode=mode, outlier_prob=0.001, outlier_scale=10.0)
            outs.append(fused_transformer_block(x, w1, w2, r, dropout_p=0.0, eps=1e-5))
        results[f"test_random_{mode}"] = outs

    return results


if __name__ == "__main__":
    test_results = test_fused_transformer_block()
