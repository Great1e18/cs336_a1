import argparse
import math
from pathlib import Path

import numpy as np
import torch
import wandb

if __package__:
    from .checkpointing import load_checkpoint, save_checkpoint
    from .dataloader import get_batch
    from .loss import cross_entropy
    from .nn import TransformerLM
    from .optimizer import AdamW, gradient_clipping
    from .scheduler import learning_rate_schedule
else:
    from checkpointing import load_checkpoint, save_checkpoint
    from dataloader import get_batch
    from loss import cross_entropy
    from nn import TransformerLM
    from optimizer import AdamW, gradient_clipping
    from scheduler import learning_rate_schedule


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="从零训练 CS336 Transformer 语言模型")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--vocab_size", type=int, default=10000)
    parser.add_argument("--seq_len", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--d_ff", type=int, default=1344, help="SwiGLU 的隐藏层宽度")
    parser.add_argument("--max_norm", type=float, default=1.0)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--max_lr", type=float, default=6e-4)
    parser.add_argument("--min_lr", type=float, default=6e-5)
    parser.add_argument("--warmup_iters", type=int, default=1000)
    parser.add_argument("--max_iters", type=int, default=10000)
    parser.add_argument("--train_data_path", type=Path, required=True)
    parser.add_argument("--valid_data_path", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, default=Path("out"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--wandb_project", default="cs336-my-pretraining-2G训练集")
    parser.add_argument("--run_name", default=None, help="WandB 实验名称")
    parser.add_argument("--no_rms_norm", action="store_true", help="禁用 RMSNorm")
    parser.add_argument("--no_rope", action="store_true", help="禁用 RoPE 位置编码")
    parser.add_argument("--norm_mode", choices=("pre", "post"), default="pre", help="归一化位置")
    parser.add_argument("--ffn_type", choices=("swiglu", "traditional_ffn"), default="swiglu", help="前馈网络类型")
    args = parser.parse_args()
    if args.max_iters <= 0:
        parser.error("--max_iters must be positive")
    return args


@torch.no_grad()
def evaluate(model: TransformerLM, valid_data: np.ndarray, batch_size: int, seq_len: int, device: str) -> float:
    model.eval()
    val_losses = []
    for _ in range(10):
        inputs, targets = get_batch(valid_data, batch_size, seq_len, device)
        val_losses.append(cross_entropy(model(inputs), targets))
    return torch.stack(val_losses).mean().item()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_data = np.memmap(args.train_data_path, dtype=np.uint16, mode="r")
    valid_data = np.memmap(args.valid_data_path, dtype=np.uint16, mode="r")
    print(f"训练集 {len(train_data)} tokens，验证集 {len(valid_data)} tokens")

    model = TransformerLM(
        vocab_size=args.vocab_size,
        seq_len=args.seq_len,
        num_layers=args.num_layers,
        d_model=args.d_model,
        num_heads=args.num_heads,
        d_ff=args.d_ff if args.ffn_type == "swiglu" else 4 * args.d_model,
        theta=None if args.no_rope else 10000.0,
        device=args.device,
        use_rms_norm=not args.no_rms_norm,
        norm_mode=args.norm_mode,
        ffn_type=args.ffn_type,
    )
    optimizer = AdamW(model.parameters(), weight_decay=args.weight_decay)

    suffix = "".join(
        f"_{name}"
        for enabled, name in (
            (args.no_rope, "no_rope"),
            (args.no_rms_norm, "no_rms_norm"),
            (args.norm_mode == "post", "post_norm"),
            (args.ffn_type == "traditional_ffn", "traditional_ffn"),
        )
        if enabled
    )
    checkpoint_path = args.out_dir / f"ckpt{suffix}.pt"
    final_path = args.out_dir / f"ckpt{suffix}_final.pt"
    start_step = 0
    if checkpoint_path.exists():
        # 已有的周期断点保存的是最后完成的步号。
        start_step = load_checkpoint(checkpoint_path, model, optimizer) + 1
        print(f"从第 {start_step} 步继续训练")

    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    with wandb.init(
        project=args.wandb_project,
        name=args.run_name,
        id=f"my_transformer_pretrain{suffix}",
        resume="allow",
        config=config,
    ) as run:
        for step in range(start_step, args.max_iters):
            lr = learning_rate_schedule(
                iter=step,
                max_lr=args.max_lr,
                min_lr=args.min_lr,
                warmup_iters=args.warmup_iters,
                cos_iters=args.max_iters,
            )
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

            model.train()
            optimizer.zero_grad()
            inputs, targets = get_batch(train_data, args.batch_size, args.seq_len, args.device)
            loss = cross_entropy(model(inputs), targets)
            loss.backward()
            gradient_clipping(model.parameters(), max_norm=args.max_norm)
            optimizer.step()

            train_loss = loss.item()
            metrics = {"train/loss": train_loss, "lr": lr}
            if step % 100 == 0 or step == args.max_iters - 1:
                val_loss = evaluate(model, valid_data, args.batch_size, args.seq_len, args.device)
                metrics.update({"val/loss": val_loss, "val/perplexity": math.exp(val_loss)})
                print(f"[{step}] train={train_loss:.4f} val={val_loss:.4f} lr={lr:.2e}", flush=True)
            elif step % 10 == 0:
                print(f"[{step}] train={train_loss:.4f} lr={lr:.2e}", flush=True)
            run.log(metrics, step=step)

            if step > 0 and step % 100 == 0:
                save_checkpoint(model, optimizer, step, checkpoint_path)

    if start_step < args.max_iters:
        save_checkpoint(model, optimizer, args.max_iters, final_path)
        save_checkpoint(model, optimizer, args.max_iters - 1, checkpoint_path)


if __name__ == "__main__":
    main()
