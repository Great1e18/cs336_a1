import math
from collections.abc import Iterable

import torch


class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        if lr < 0 or eps < 0 or weight_decay < 0:
            raise ValueError("expected lr >= 0, eps >= 0, and weight_decay >= 0")
        if any(not 0 <= beta < 1 for beta in betas):
            raise ValueError("betas must be in [0, 1)")
        defaults = {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay}
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            decay = 1 - lr * group["weight_decay"]

            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError("AdamW does not support sparse gradients")

                state = self.state[param]
                if not state:
                    state["t"] = 0
                    state["m"] = torch.zeros_like(param)
                    state["v"] = torch.zeros_like(param)

                state["t"] += 1
                step = state["t"]
                first_moment = state["m"]
                second_moment = state["v"]
                first_moment.mul_(beta1).add_(grad, alpha=1 - beta1)
                second_moment.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                step_size = lr * math.sqrt(1 - beta2**step) / (1 - beta1**step)
                denominator = second_moment.sqrt().add_(eps)
                # 按作业伪代码执行：先更新参数，再做解耦权重衰减。
                param.addcdiv_(first_moment, denominator, value=-step_size)
                param.mul_(decay)

        return loss


@torch.no_grad()
def gradient_clipping(parameter: Iterable[torch.Tensor], max_norm: float) -> None:
    """用同一个系数缩放所有梯度，使全局 L2 范数不超过上限。"""
    if max_norm < 0:
        raise ValueError("max_norm must be non-negative")

    gradients = [param.grad for param in parameter if param.grad is not None]
    if not gradients:
        return

    device = gradients[0].device
    norms = torch.stack(
        [
            torch.linalg.vector_norm(
                grad, dtype=torch.float32 if grad.dtype in (torch.float16, torch.bfloat16) else None
            ).to(device)
            for grad in gradients
        ]
    )
    total_norm = torch.linalg.vector_norm(norms)
    scale = (max_norm / (total_norm + 1e-6)).clamp(max=1.0)
    for grad in gradients:
        grad.mul_(scale.to(grad.device))
