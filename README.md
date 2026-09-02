# CS336 Assignment 1 — Building a Transformer LM（个人作业实现）

> **声明：** 本项目是我个人学习 **Stanford CS336《Language Models from Scratch》** 课程的 **Assignment 1（Basics: Building a Transformer LM）** 时的课程作业成果。本项目中的所有代码、注释与文档均由我本人完成，**并非课程官方答案**，也不保证与官方/其他同学的解法一致，仅供个人学习交流与复盘参考。如果你正在修这门课，请遵守课程关于 AI 工具与学术诚信的规定，独立思考完成作业。

课程作业说明文档见仓库根目录的 [`cs336_assignment1_basics.pdf`](../cs336_assignment1_basics.pdf)（Stanford CS336 Spring 2026, Version 26.0.3）。

---

## 一、项目简介

本作业的目标是 **从零构建并训练一个标准的 Transformer 语言模型（LM）**，不借助 `torch.nn` / `torch.nn.functional` / `torch.optim` 中现成的模型层与优化器（仅允许使用 `nn.Parameter`、`nn.Module` 等容器类和 `torch.optim.Optimizer` 基类）。整个流程包括：

1. **字节级 BPE 分词器**（训练 + 编码/解码），在 TinyStories 数据集上训练出词表大小为 10000 的分词器；
2. **Transformer 语言模型**（Token Embedding、RMSNorm、RoPE 旋转位置编码、因果多头自注意力、SwiGLU FFN、Pre-norm 结构）；
3. **训练基础设施**：Cross-Entropy 损失、AdamW 优化器、余弦学习率调度 + warmup、梯度裁剪、数据加载、Checkpoint 断点保存/恢复、WandB 实验监控；
4. **消融实验**：分别去掉 RMSNorm、RoPE、把 SwiGLU 换成传统 FFN，对比训练曲线。

数据流程：`train_bpe.py`（训练分词器）→ `prepare_dataset.py`（流式把文本编码成 `uint16` 的 `.bin` 文件）→ `split.py`（切分 train/valid）→ `train.py`（训练 Transformer LM）。

---

## 二、目录结构

```
cs336_basics/
├── tokenizer.py          # BPE 分词器：encode / decode / encode_iterable，支持 special tokens
├── train_bpe.py          # BPE 分词器训练：预分词 + 增量式 merge 计数 + 优先队列
├── prepare_dataset.py    # 用训练好的分词器把文本流式编码为 uint16 的 .bin 数据集
├── split.py              # 把 .bin 数据集按 9:1 切分为 train / valid
├── nn.py                 # Transformer 架构（从零实现）：Linear/Embedding/RMSNorm/RoPE/Attention/SwiGLU/TransformerLM
├── loss.py               # 数值稳定的 cross-entropy 损失
├── optimizer.py          # 从零实现的 AdamW + 全局梯度裁剪
├── scheduler.py          # 余弦学习率调度（warmup + 余弦退火 + min_lr 兜底）
├── dataloader.py         # 基于 np.memmap 的随机 batch 采样
├── checkpointing.py      # checkpoint 保存 / 加载（模型 + 优化器 + iter）
├── train.py              # 主训练脚本（含 WandB 记录与消融开关）
└── data/                 # TinyStories 数据、分词器产物（vocab.json / merges.txt）、.bin 数据集
```

---

## 三、实现的技术点

### 3.1 BPE 分词器（Byte-Pair Encoding Tokenizer）

对应作业 §2 及 Problems `train_bpe` / `tokenizer`。

- **字节级 BPE**：将任意 Unicode 字符串编码为 UTF-8 字节序列后做 BPE，词表初始化为全部 256 个字节（`bytes([i])`），天然解决 OOV 问题；
- **GPT-2 正则预分词**：采用 `gpt2_pat`（`'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`）对语料做粗粒度预切分，只统计**预分词边界内**的字节对频次，避免跨词合并产生 `dog!`/`dog.` 之类的碎片 token；
- **增量式 merge 计数**：用 `word_cache` 缓存每个预分词的字节序列，用 `stats`（pair → 频次）+ `indices`（pair → 出现过的词下标）+ **优先队列（小顶堆）** 维护所有相邻字节对。每次 merge 只更新与合并位置相邻的 pair，而不是全量重新扫描，大幅加速训练；
- **Special tokens**：`<|endoftext|>` 作为文档边界，BPE 训练时用 `re.split` 分割剔除、不参与 merge 计数；编码时用预编译正则保证它们永远不被拆开；
- **编码**：`encode` 先预分词 → 每个预分词内按 merges 顺序（rank 从小到大）贪心合并；`encode_iterable` 用 `yield from` 流式产出 token ID，配合 `prepare_dataset.py` 的分块读取，使内存占用与文件大小无关（常数内存）；
- **解码**：`decode` 把 ID 对应的字节拼接后用 `errors="replace"` 解码回 UTF-8，非法字节以 U+FFFD 替代。

### 3.2 Transformer 语言模型（从零实现）

对应作业 §3 及 Problems `linear` / `embedding` / `rmsnorm` / `rope` / `scaled_dot_product_attention` / `multihead_self_attention` / `transformer_block` / `transformer_lm`。

- **Linear 模块**：无 bias，权重形状 `(out, in)`，用 `trunc_normal_` 按 $\mathcal{N}(0, \frac{2}{d_{in}+d_{out}})$、截断 $[-3\sigma, 3\sigma]$ 初始化；`torch.einsum("...i, oi -> ...o", x, W)` 实现 `x @ W.T`；
- **Embedding 模块**：用 `token_ids` 直接索引权重矩阵 `weight[token_ids]`，形状 `(vocab_size, d_model)`，按 $\mathcal{N}(0, 1)$ 截断初始化；
- **RMSNorm**（§3.4.1）：`RMS(x) = sqrt(mean(x²) + eps)`，`out = (x / RMS(x)) * gain`，其中 `gain` 是可学习参数、`eps=1e-5`；**计算前先 upcast 到 `float32` 防止平方溢出，算完再 downcast 回原 dtype**；
- **RoPE 旋转位置编码**（§3.4.3）：按 $\theta_i = i \cdot \Theta^{\frac{2k-2}{d}}$（`Θ = 10000`）对 $Q$、$K$ 的相邻维度对做二维旋转；用 `register_buffer(persistent=False)` 预计算好 `cos_cached` / `sin_cached`，跨层、跨 batch 复用，无学习参数；**只作用于 Q、K，不作用于 V**；
- **Softmax**：先减最大值再做 `exp`，防止 `inf/inf = NaN`；
- **Scaled Dot-Product Attention**（§3.4.4）：`Attention(Q,K,V) = softmax(QKᵀ/√d_k)V`，支持任意 batch-like 维度（`einsum` 实现）；mask 中 `False` 的位置用 `masked_fill` 填 `-inf`；
- **Causal Multi-Head Self-Attention**（§3.4.5）：`d_k = d_v = d_model / num_heads`，Q/K/V 三个投影 + 输出投影共 4 个 Linear；用 `rearrange` 把 `(…, s, h·d_k)` 拆成多头 `(…, h, s, d_k)`，对每个头独立做带因果三角掩码的注意力，再拼回去做输出投影；RoPE 在多头拆分**之后**施加（此时 head 维度被当作 batch 维度）；
- **SwiGLU FFN**（§3.4.2）：`FFN(x) = W₂(SiLU(W₁x) ⊙ W₃x)`，`SiLU(x)=x·sigmoid(x)`；`d_ff = 8/3 × d_model` 并取 64 的倍数（本实验用 1344）；同时实现了 **Traditional FFN**（`ReLU` 两段线性）作为消融对比；
- **Pre-norm Transformer Block**（§3.4）：`x ← x + Attention(RMSNorm(x))`，`x ← x + FFN(RMSNorm(x))`，两个子层均有残差连接；也支持 `post` 模式与去掉 RMSNorm（`nn.Identity()`）作为消融开关；
- **TransformerLM**（§3.5）：`TokenEmbedding → N 个 TransformerBlock → 最终 RMSNorm → Linear LM Head`，输入 `(B, S)` 的 token ID，输出 `(B, S, vocab_size)` 的 logits。

### 3.3 训练基础设施

对应作业 §4、§5 及 Problems `cross_entropy` / `adamw` / `learning_rate_schedule` / `gradient_clipping` / `data_loading` / `checkpointing` / `training_together`。

- **Cross-Entropy 损失**（§4.1）：用 `logsumexp` 技巧——先减最大值、再 `log(Σ exp(·))`，最后 `log_sum_exp - target_logits` 并取均值，规避数值溢出；
- **AdamW 优化器**（§4.3，从零实现）：维护一阶矩 `m` 与二阶矩 `v`，带**偏差校正** `lr·√(1-β₂ᵗ)/(1-β₁ᵗ)`；**权重衰减与梯度更新解耦**（`θ ← θ·(1 - lr·λ)`），默认 `β=(0.9,0.999)`、`eps=1e-8`、`weight_decay=0.1`；
- **余弦学习率调度**（§4.4）：warmup 阶段 `lr` 线性升到 `max_lr`，随后余弦退火到 `min_lr`，超过 `cos_iters` 后保持 `min_lr`；
- **梯度裁剪**（§4.5）：按全局 L2 范数裁剪，`max_norm=1.0`、`eps=1e-6`，防止梯度爆炸；
- **数据加载**（§5.1）：`np.memmap` 惰性加载大 `.bin` 数据集，随机裁剪出 `(batch_size, seq_len)` 的 `x` 与对应的 `y`（右移一位的 next-token）；
- **Checkpoint 断点保存**（§5.2）：`save_checkpoint` 存下 `model_state_dict + optimizer_state_dict + iter`，`load_checkpoint` 恢复后可**从断点续训**（`train.py` 会自动检测 `out/` 下对应实验的 ckpt 并 resume）；
- **WandB 实验监控**（§7.1）：每个训练步记录 `lr`，每 100 步记录 `train/loss`、`val/loss`、`val/perplexity`；通过固定的 `run_id` + `resume="allow"` 支持断点续传时的日志续写。

---

## 四、训练配置（TinyStories）

```text
vocab_size    = 10,000      # BPE 词表大小
seq_len       = 256         # 上下文长度
num_layers    = 4           # Transformer 层数
d_model       = 512
num_heads     = 8
d_ff          = 1344        # SwiGLU: 8/3 × 512 取 64 的倍数
RoPE theta    = 10,000
batch_size    = 32
max_iters     = 10,000      # 共 32 × 10000 × 256 ≈ 82M tokens
max_lr        = 6e-4        # 余弦调度峰值学习率
min_lr        = 6e-5
warmup_iters  = 1,000
weight_decay  = 0.1
max_norm      = 1.0         # 梯度裁剪
```

模型规模约为 **2200 万参数（含词嵌入）**。训练/验证使用 `np.memmap` 加载 `uint16` 的 `.bin` 文件（`data/TinyStoriesV2-GPT4-train.bin`、`data/TinyStoriesV2-GPT4-valid.bin`）。

运行命令示例：

```bash
# 基线
python train.py --train_data_path data/TinyStoriesV2-GPT4-train.bin --valid_data_path data/TinyStoriesV2-GPT4-valid.bin

# 消融实验
python train.py ... --no_rms_norm                                   # 去掉 RMSNorm
python train.py ... --no_rope                                       # 去掉 RoPE 位置编码
python train.py ... --ffn_type traditional_ffn                      # SwiGLU → 传统 ReLU FFN
python train.py ... --norm_mode post                                # pre-norm → post-norm
```

---

## 五、消融实验

作业 §7.3 要求通过修改架构观察 Transformer 各组件的作用。我以基线模型（**my Transformer pretrain**）为参照，分别做了三种消融：去掉 RMSNorm（**no RMS norm**）、去掉 RoPE 位置编码（**No RoPE**，绿色线）、把 SwiGLU 换成传统 ReLU FFN（**traditional FFN**，红色线）。下图是 WandB 导出的两组消融实验学习曲线（蓝线为基线）：

<img width="3792" height="1992" alt="W B Chart 2026_8_29 16_44_21" src="https://github.com/user-attachments/assets/c7eef244-2c50-4eab-a06a-24206d95961f" />
<img width="3792" height="1992" alt="W B Chart 2026_8_29 16_44_47" src="https://github.com/user-attachments/assets/483f080c-355f-4fb1-98d9-7a1dc3145b6f" />

各实验在 **iter 9999**（最后一次验证评估）的指标：

| 实验（WandB run） | train/loss | val/loss | val/perplexity |
|---|---|---|---|
| my_transformer_pretrain（基线，蓝） | 1.512 | 1.520 | 4.57 |
| my_transformer_pretrain_no_rms_norm（紫） | 1.573 | 1.577 | 4.84 |
| my_transformer_pretrain_no_rope（绿） | 1.677 | 1.603 | 4.97 |
| my_transformer_pretrain_traditional_ffn（红） | 1.517 | 1.450 | 4.26 |

> 注：以上为各配置**单次运行**在最后一个验证步的结果，相邻 iteration 之间的验证损失波动即可达 ±0.1 左右，因此表中差值并不显著。

### 为什么消融实验几乎没有拉开差距？

这次消融整体是"失败的"——四条曲线几乎重合，去掉任一组件都不疼不痒。我认为这**主要是实验设置的问题，而不是这些组件无用**，主要原因如下：

1. **上下文太短（`seq_len=256`），RoPE 的长处完全发挥不出来。**
   RoPE 的价值体现在对**长距离位置关系**和**长度外推**的建模上。作业 PDF 在 NoPE 消融（§7.3）中也明确指出：带因果掩码的 decoder-only Transformer 在理论上可以不借助显式位置编码、仅凭掩码结构就推断出相对/绝对位置信息（[Tsai et al., 2019]；[Kazemnejad et al., 2023]）。在 256 token 的短上下文里，模型用 token 内容 + 因果掩码就足以区分位置，所以去掉 RoPE 几乎无损失。

2. **模型太浅太小（只有 4 层、`d_model=512`）。**
   RMSNorm、SwiGLU 门控这类组件的优势在**更深、更大的网络**中才显著：更深时梯度流/训练稳定性问题才会凸显，门控机制的容量收益也才更明显。4 层 + pre-norm 残差结构下，把 RMSNorm 换成 `nn.Identity()` 后梯度仍能顺畅流动，配合本来就偏保守的 lr 和梯度裁剪，根本不会触发课程所期待的那种"去掉归一化就发散"的现象，只是略差一点。

3. **单次运行、无随机种子、噪声太大，无法得出可靠结论。**
   每个配置只跑了一次，而验证损失在相邻 iteration 之间就能抖 ±0.1。四个实验最终 val/loss 落在 1.45–1.60 的狭窄区间，这个区间和 run-to-run 的噪声在同一量级。要做严谨的消融对比，应该**多次重复取平均并给出误差棒**。

4. **数据集太简单。**
   TinyStories 是合成生成的短小儿童故事，词汇、句式简单、长程依赖少，各类架构都能很快逼近相近的损失下界，组件差异被"问题太容易"掩盖。作业也提示：对组件做公平验证时，应该考虑在更难的 OpenWebText 上检验。

**结论与改进方向：** 要做出有明显差异的消融，应当：(a) 加深加宽模型（如 8~12 层）；(b) 拉长上下文（如 1024+）以暴露 RoPE 对长程位置建模的收益；(c) 多次重复取平均、控制随机种子、给出误差棒；(d) 在更难的数据集（如 OpenWebText）上验证。这也是后续做 Assignment 2/3 与 leaderboard 时值得复用的实验方法论。

---

## 六、总结与反思

- 这个作业让我完整走了一遍"从 0 搭一个小型 GPT"的全流程：BPE 分词 → 数据编码 → Transformer 各模块手写 → 训练循环 → 断点续训 → WandB 监控 → 消融分析，对 Transformer 的每个组件都有了第一手的理解。
- 代码里保留了大量**中文学习注释**，记录了我当时对 einsum、rearrange、AdamW 偏差校正、RoPE 旋转推导、RMSNorm 上浮精度等细节的思考，方便日后复习。
- 消融实验虽然没有得到显著的组件差异，但正因为"失败"才暴露了实验设计（规模、上下文、样本量、公平对比）的重要性，这本身也是一次有价值的收获。

---

*个人学习作业，仅供交流参考，非课程官方答案。*
=======
<img width="3792" height="1992" alt="W B Chart 2026_8_30 13_49_58" src="https://github.com/user-attachments/assets/68f95357-5108-4f72-ac28-4d4870c711e2" />
<img width="3792" height="1992" alt="W B Chart 2026_8_30 13_50_25" src="https://github.com/user-attachments/assets/e23c7189-7490-4a28-8249-120bbbc2833a" />
