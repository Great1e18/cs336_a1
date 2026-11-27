import math

import torch
from einops import rearrange
from torch import nn


class Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features, device=device, dtype=dtype))
        std = math.sqrt(2 / (in_features + out_features))
        nn.init.trunc_normal_(self.weight, mean=0.0, std=std, a=-3 * std, b=3 * std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.einsum("...i, oi -> ...o", x, self.weight)


class Embedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype))
        nn.init.trunc_normal_(self.weight, std=1.0, a=-3.0, b=3.0)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.weight[token_ids]


def scaled_dot_product_attention(
    Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask: torch.Tensor | None = None
) -> torch.Tensor:
    scores = (Q @ K.mT) / math.sqrt(Q.shape[-1])

    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
        # 全遮挡的行先置零，避免 softmax 对一整行 -inf 产生 NaN。
        scores = scores.masked_fill(~mask.any(dim=-1, keepdim=True), 0.0)

    probabilities = softmax(scores, dim=-1)
    if mask is not None:
        probabilities = probabilities.masked_fill(~mask, 0.0)
    return probabilities @ V


def softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    original_dtype = x.dtype
    if original_dtype in (torch.float16, torch.bfloat16):
        x = x.float()
    exp_x = (x - x.amax(dim=dim, keepdim=True)).exp()
    probabilities = exp_x / exp_x.sum(dim=dim, keepdim=True)
    return probabilities.to(original_dtype) if x.dtype != original_dtype else probabilities


class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        if d_k <= 0 or d_k % 2:
            raise ValueError("RoPE requires a positive, even head dimension")
        # 第 i 对特征在位置 pos 的旋转角为 pos × theta^(-2i / d_k)。
        powers = torch.arange(0, d_k, 2, device=device, dtype=torch.float32) / d_k
        freq = theta ** (-powers)
        pos = torch.arange(max_seq_len, device=device, dtype=torch.float32)
        angles = torch.outer(pos, freq)
        self.register_buffer("cos_cached", angles.cos(), persistent=False)
        self.register_buffer("sin_cached", angles.sin(), persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        cos = self.cos_cached[token_positions]
        sin = self.sin_cached[token_positions]
        # 每个样本的 token 位置同时适用于该样本的所有注意力头。
        if x.ndim == cos.ndim + 1 and token_positions.shape[:-1] == x.shape[:-3]:
            cos = cos.unsqueeze(-3)
            sin = sin.unsqueeze(-3)
        cos = cos.to(x.dtype)
        sin = sin.to(x.dtype)
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]

        output = torch.empty_like(x)
        output[..., 0::2] = cos * x_even - sin * x_odd
        output[..., 1::2] = sin * x_even + cos * x_odd
        return output


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_dtype = x.dtype
        if original_dtype in (torch.float16, torch.bfloat16):
            x = x.float()
        inverse_rms = (x.square().mean(dim=-1, keepdim=True) + self.eps).rsqrt()
        return (x * inverse_rms * self.weight).to(original_dtype)


class CausalSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        seq_len: int | None,
        theta: float | None,
        device=None,
        dtype=None,
    ):
        super().__init__()
        if d_model <= 0 or num_heads <= 0 or d_model % num_heads:
            raise ValueError("d_model must be positive and divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.weightq = Linear(d_model, d_model, device=device, dtype=dtype)
        self.weightk = Linear(d_model, d_model, device=device, dtype=dtype)
        self.weightv = Linear(d_model, d_model, device=device, dtype=dtype)
        self.output_weight = Linear(d_model, d_model, device=device, dtype=dtype)
        if theta is not None and seq_len is not None:
            self.RoPE = RotaryPositionalEmbedding(theta, self.d_k, seq_len, device)
        else:
            self.RoPE = None

    def forward(self, x: torch.Tensor, token_position: torch.Tensor | None = None) -> torch.Tensor:
        seq_len = x.shape[-2]

        q, k, v = self.weightq(x), self.weightk(x), self.weightv(x)
        q = rearrange(q, "... s (h d_k) -> ... h s d_k", h=self.num_heads)
        k = rearrange(k, "... s (h d_k) -> ... h s d_k", h=self.num_heads)
        v = rearrange(v, "... s (h d_k) -> ... h s d_k", h=self.num_heads)

        if self.RoPE is not None:
            if token_position is None:
                token_position = torch.arange(seq_len, device=x.device)
            q = self.RoPE(q, token_position)
            k = self.RoPE(k, token_position)

        mask = torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool).tril_()
        attention_out = scaled_dot_product_attention(q, k, v, mask)

        attention_out = rearrange(attention_out, "... h s d -> ... s (h d)")
        return self.output_weight(attention_out)


def SiLU(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, device=None, dtype=None):
        super().__init__()
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.w1(x)
        signal = self.w3(x)
        return self.w2(SiLU(gate) * signal)


def ReLU(x: torch.Tensor) -> torch.Tensor:
    return torch.relu(x)


class TraditionalFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int, device=None, dtype=None):
        super().__init__()
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(ReLU(self.w1(x)))


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        seq_len: int | None,
        theta: float | None,
        d_ff: int,
        device=None,
        dtype=None,
        use_rms_norm: bool = True,
        norm_mode: str = "pre",
        ffn_type: str = "swiglu",
    ):
        super().__init__()
        if norm_mode not in ("pre", "post"):
            raise ValueError(f"unknown norm mode: {norm_mode}")
        if ffn_type not in ("swiglu", "traditional_ffn"):
            raise ValueError(f"unknown feed-forward network type: {ffn_type}")

        self.attention = CausalSelfAttention(d_model, num_heads, seq_len, theta, device, dtype)
        if use_rms_norm:
            self.norm1 = RMSNorm(d_model, device=device, dtype=dtype)
            self.norm2 = RMSNorm(d_model, device=device, dtype=dtype)
        else:
            self.norm1 = nn.Identity()
            self.norm2 = nn.Identity()
        ffn_class = SwiGLU if ffn_type == "swiglu" else TraditionalFFN
        self.ffn = ffn_class(d_model, d_ff, device=device, dtype=dtype)
        self.norm_mode = norm_mode

    def forward(self, x: torch.Tensor, token_position: torch.Tensor) -> torch.Tensor:
        if self.norm_mode == "pre":
            x = x + self.attention(self.norm1(x), token_position)
            x = x + self.ffn(self.norm2(x))
        else:
            x = self.norm1(x + self.attention(x, token_position))
            x = self.norm2(x + self.ffn(x))
        return x


class TransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        theta: float | None,
        device=None,
        dtype=None,
        use_rms_norm: bool = True,
        norm_mode: str = "pre",
        ffn_type: str = "swiglu",
    ):
        super().__init__()
        self.token_embedding = Embedding(vocab_size, d_model, device, dtype)
        self.layers = nn.ModuleList(
            TransformerBlock(
                d_model,
                num_heads,
                seq_len,
                theta,
                d_ff,
                device,
                dtype,
                use_rms_norm,
                norm_mode,
                ffn_type,
            )
            for _ in range(num_layers)
        )
        if use_rms_norm:
            self.norm = RMSNorm(d_model=d_model, device=device, dtype=dtype)
        else:
            self.norm = nn.Identity()
        self.output_embedding = Linear(d_model, vocab_size, device, dtype)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        token_position = torch.arange(token_ids.shape[-1], device=token_ids.device)

        x = self.token_embedding(token_ids)
        for layer in self.layers:
            x = layer(x, token_position)
        return self.output_embedding(self.norm(x))
