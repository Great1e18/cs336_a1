import math


def learning_rate_schedule(iter: int, max_lr: float, min_lr: float, warmup_iters: int, cos_iters: int) -> float:
    """先线性 warmup，再做余弦退火，结束后保持最低学习率。"""
    if warmup_iters < 0 or cos_iters < 0:
        raise ValueError("schedule lengths must be non-negative")
    if iter < warmup_iters:
        return max_lr * (iter / warmup_iters)
    if iter >= cos_iters:
        return min_lr

    progress = (iter - warmup_iters) / (cos_iters - warmup_iters)
    return min_lr + (max_lr - min_lr) * (1 + math.cos(math.pi * progress)) / 2
