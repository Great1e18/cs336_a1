import torch


def cross_entropy(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """计算最后一维上的交叉熵，再对所有目标取平均。"""
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()

    # 在平移后的坐标中做减法，避免先加回最大值时丢掉小的损失。
    shifted = logits - logits.amax(dim=-1, keepdim=True)
    target_logits = shifted.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    return (shifted.exp().sum(dim=-1).log() - target_logits).mean()
