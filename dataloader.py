import torch
import numpy as np
import numpy.typing as npt
def get_batch(
    dataset:npt.NDArray, #这个的意思就是dataset是一个numpy.array
    batch_size:int,
    seq_len:int,
    device:str
) -> tuple[torch.Tensor, torch.Tensor]:
    """
        从 Numpy 数组数据集中随机采样一个批次。
        参数:
            dataset: 1D Numpy 数组 (Token IDs)
            batch_size: 批大小 (B)
            context_length: 上下文长度 (m)
            device: 设备字符串 ('cpu', 'cuda', 'mps')
    """
    n = len(dataset)
    max_idx = n-seq_len-1
    ix = torch.randint(0, max_idx, (batch_size,)) #(batch_size,)是一个包含batch_size个元素的一维元组
    x_stack = [dataset[i:i+seq_len] for i in ix]
    y_stack = [dataset[i+1:i+seq_len+1] for i in ix]
    #转换为 PyTorch 张量并移动到指定设备
    x = torch.from_numpy(np.array(x_stack)).to(device).long()
    y = torch.from_numpy(np.array(y_stack)).to(device).long()
    return x, y
