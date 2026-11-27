import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO

import torch


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iter: int,
    output: str | os.PathLike | BinaryIO,
) -> None:
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "iter": iter,
    }
    if not isinstance(output, (str, os.PathLike)):
        torch.save(checkpoint, output)
        return

    path = Path(output)
    # 保存成功后才替换旧断点，避免写入中断时破坏可用的断点。
    with TemporaryDirectory(dir=path.parent) as directory:
        temp_path = Path(directory) / path.name
        with temp_path.open("wb") as file:
            torch.save(checkpoint, file)
        temp_path.replace(path)


def load_checkpoint(
    source: str | os.PathLike | BinaryIO,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint["iter"]
