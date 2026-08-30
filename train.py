import torch
import os
import argparse
import wandb
import numpy as np
from nn import TransformerLM
from loss import cross_entropy
from optimizer import AdamW, gradient_clipping
from scheduler import learning_rate_schedule
from checkpointing import save_checkpoint, load_checkpoint
from dataloader import get_batch
import math
def main():
    parser = argparse.ArgumentParser() #定义一个参数解析器
    parser.add_argument("--batch_size", type=int, default=32)
    #TransformerLM的超参数
    parser.add_argument("--vocab_size", type=int, default=10000)
    parser.add_argument("--seq_len", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--d_ff", type=int, default=1344) #d_model*(8/3),但要是64的倍数
    #optimizer里面的超参数
    parser.add_argument("--max_norm", type=float, default=1.0)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    #scheduler里面的超参数
    parser.add_argument("--max_lr", type=float, default=6e-4)
    parser.add_argument("--min_lr", type=float, default=6e-5)
    parser.add_argument("--warmup_iters", type=int, default=1000)
    #最大训练轮数
    parser.add_argument("--max_iters", type=int, default=10000)
    # --- 路径与系统 ---
    parser.add_argument("--train_data_path", type=str, required=True)
    parser.add_argument("--valid_data_path", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="out")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    # --- WandB 设置 ---
    parser.add_argument("--wandb_project", type=str, default="cs336-my-pretraining-2G训练集")
    parser.add_argument("--run_name", type=str, default=None, help="WandB 实验名称")
    # --- 实验/消融 (Ablation) 开关 ---
    parser.add_argument("--no_rms_norm", action="store_true", help="禁用RMSNorm") #action="store_true"的意思是默认是False，但是如果有输入就是True
    parser.add_argument("--no_rope", action="store_true",help="禁用RoPE位置编码")
    parser.add_argument("--norm_mode", type=str, choices=["pre","post"], default="pre", help="归一化位置")
    parser.add_argument("--ffn_type", type=str, default="swiglu", choices=["swiglu", "traditional_ffn"], help="前馈网络类型")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    train_data = np.memmap(args.train_data_path, dtype=np.uint16, mode="r")
    valid_data = np.memmap(args.valid_data_path, dtype=np.uint16, mode="r")
    print(f"训练集大小：{len(train_data)}tokens")
    print(f"测试集大小：{len(valid_data)}tokens")
    #消融实验参数
    use_theta = None if args.no_rope else 10000.0
    use_rms_norm = not args.no_rms_norm
    norm_mode = args.norm_mode
    ffn_type = args.ffn_type
    if ffn_type == "swiglu":
        d_ff = args.d_ff
    elif ffn_type == "traditional_ffn":
        d_ff = args.d_model*4
    #模型初始化
    model = TransformerLM(
        vocab_size=args.vocab_size,
        seq_len=args.seq_len,
        num_layers=args.num_layers,
        d_model=args.d_model,
        num_heads=args.num_heads,
        d_ff=d_ff,
        theta=use_theta,
        device=args.device,
        use_rms_norm=use_rms_norm,
        norm_mode=norm_mode
    )
    print(f"Model Config:UseRMSNorm={use_rms_norm},Norm={args.norm_mode},RoPE={not args.no_rope}")
    optimizer = AdamW(model.parameters(),weight_decay=args.weight_decay)
    start_iter = 0
    if use_theta is None:
        ckpt_p = "ckpt_no_rope.pt"
        run_id ="my_transformer_pretrain_no_rope"
    elif not use_rms_norm:
        ckpt_p = "ckpt_no_rms_norm.pt"
        run_id ="my_transformer_pretrain_no_rms_norm"
    elif norm_mode == "post":
        ckpt_p = "ckpt_post_norm.pt"
        run_id ="my_transformer_pretrain_post_norm"
    elif ffn_type == "traditional_ffn":
        ckpt_p = "ckpt_traditional_ffn.pt"
        run_id ="my_transformer_pretrain_traditional_ffn"
    else:
        ckpt_p = "ckpt.pt"
        run_id ="my_transformer_pretrain"
    ckpt_path = os.path.join(args.out_dir, ckpt_p) #ckpt:checkpoint,ckpt_path是断点的存储路径
    if os.path.exists(ckpt_path):
        start_iter = load_checkpoint(ckpt_path, model, optimizer) #load_checkpoint是在checkpointing.py里面写的
        print(f"Resuming from iteration {start_iter}")
    wandb.init(
        project=args.wandb_project,
        name=args.run_name,
        id=run_id,  # 1. 指定唯一的 Run ID
        resume="allow",  # 2. 允许在该 ID 已存在时追加写入
        config=args
    )
    for iter in range(start_iter, args.max_iters):
        lr = learning_rate_schedule(iter=iter, max_lr=args.max_lr, min_lr=args.min_lr, warmup_iters=args.warmup_iters, cos_iters=args.max_iters)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr #根据当前iter改变学习率lr
        print(f"lr:{lr}")
        ###以下为一整个训练步###
        model.train() #模型进入训练状态
        optimizer.zero_grad() #清空之前的梯度
        x,y = get_batch(train_data, batch_size=args.batch_size, seq_len=args.seq_len, device=args.device)
        logits = model(x) #前向传播
        loss = cross_entropy(logits, y)
        loss.backward() #反向传播，计算当前梯度
        gradient_clipping(model.parameters(), max_norm=args.max_norm) #梯度裁剪
        optimizer.step() #更新参数
        print(f"[Iter {iter}] 本步结束, loss: {loss.item():.4f}", flush=True)
        ###一个训练步结束###
        if iter%100==0 or iter==args.max_iters-1:
            model.eval() #模型进入测试模式
            with torch.no_grad():
                val_losses = []
                for _ in range(10):
                    vx, vy = get_batch(valid_data, batch_size=args.batch_size, seq_len=args.seq_len, device=args.device)
                    v_logits = model(vx)
                    v_loss = cross_entropy(v_logits, vy)
                    val_losses.append(v_loss.item())
                mean_val_loss = sum(val_losses) / len(val_losses)
                print(f"Iter {iter}: train_loss {loss.item():.4f}, val_loss {mean_val_loss:.4f}, lr {lr:.2e}")
                wandb.log({
                    "train/loss": loss.item(), 
                    "val/loss": mean_val_loss, 
                    "val/perplexity": math.exp(mean_val_loss),
                    "lr": lr, 
                })
        if iter%100==0 and iter>0:
            save_checkpoint(model=model, optimizer=optimizer, iter=iter, output=ckpt_path)
    # 训练结束保存最终模型
    save_checkpoint(model, optimizer, args.max_iters, os.path.join(args.out_dir, "ckpt_final.pt"))
    wandb.finish()
if __name__ == "__main__":
    main()
    
