import torch
import os
import typing
def save_checkpoint(
    model:torch.nn.Module, 
    optimizer:torch.optim.Optimizer, 
    iter:int, 
    output:typing.Union[str, os.PathLike, typing.BinaryIO, typing.IO[bytes]]
):
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "iter": iter
    }
    torch.save(checkpoint, output)
def load_checkpoint(
    source:typing.Union[str, os.PathLike, typing.BinaryIO, typing.IO[bytes]],
    model:torch.nn.Module,
    optimizer:torch.optim.Optimizer
) -> int:
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint["iter"]
