import torch

def Adam(params, lr=0.001, betas=(0.9, 0.999), eps=1e-08, weight_decay=0):
    return torch.optim.Adam(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)

##################################################################################################################################################


import torch

# def Adam(params, lr=0.001, betas=(0.9, 0.999), eps=1e-08, weight_decay=0):
#     return torch.optim.Adam(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)

def test_Adam():
    results = {}
    core_keys = ("lr", "betas", "eps", "weight_decay")

    # Test Case 1: Default parameters
    params1 = [torch.randn(2, 2, device='cuda', requires_grad=True)]
    optimizer1 = Adam(params1)
    results["test_case_1"] = {k: optimizer1.defaults[k] for k in core_keys}

    # Test Case 2: Custom learning rate
    params2 = [torch.randn(2, 2, device='cuda', requires_grad=True)]
    optimizer2 = Adam(params2, lr=0.01)
    results["test_case_2"] = {k: optimizer2.defaults[k] for k in core_keys}

    # Test Case 3: Custom betas
    params3 = [torch.randn(2, 2, device='cuda', requires_grad=True)]
    optimizer3 = Adam(params3, betas=(0.85, 0.95))
    results["test_case_3"] = {k: optimizer3.defaults[k] for k in core_keys}

    # Test Case 4: Custom weight decay
    params4 = [torch.randn(2, 2, device='cuda', requires_grad=True)]
    optimizer4 = Adam(params4, weight_decay=0.01)
    results["test_case_4"] = {k: optimizer4.defaults[k] for k in core_keys}

    for i, (params, optimizer) in enumerate([
        (params1, optimizer1), (params2, optimizer2),
        (params3, optimizer3), (params4, optimizer4)
    ]):
        for step in range(2):
            params[0].grad = torch.full_like(params[0], 0.25 if step == 0 else -0.5)
            optimizer.step()
            results[f"update_{i}_{step}"] = params[0].detach().clone()
    return results


if __name__ == "__main__":
    test_results = test_Adam()
