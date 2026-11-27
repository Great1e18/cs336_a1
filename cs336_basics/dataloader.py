import numpy as np
import numpy.typing as npt
import torch


def get_batch(
    dataset: npt.NDArray,
    batch_size: int,
    seq_len: int,
    device: str | torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """随机采样连续 token，目标序列比输入向右偏移一位。"""
    if dataset.ndim != 1:
        raise ValueError("dataset must be a one-dimensional array of token IDs")
    if batch_size <= 0 or seq_len <= 0:
        raise ValueError("batch_size and seq_len must be positive")
    num_starts = len(dataset) - seq_len
    if num_starts <= 0:
        raise ValueError("dataset must contain at least seq_len + 1 tokens")

    starts = torch.randint(num_starts, (batch_size,), device="cpu").numpy()
    offsets = starts[:, None] + np.arange(seq_len + 1)
    tokens = torch.from_numpy(dataset[offsets].astype(np.int64, copy=False)).to(device)
    return tokens[:, :-1], tokens[:, 1:]
