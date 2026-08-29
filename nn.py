import torch
import torch.nn as nn
import math
from einops import rearrange
class Linear(nn.Module):
    def __init__(self,in_features:int,out_features:int,device=None,dtype=None):
        super().__init__()
        ###factory_kwargs={"device":device,"dtype":dtype} #kwargs:keyword arguments
        self.weight=nn.Parameter(torch.empty(out_features,in_features,device=device,dtype=dtype))
        std=(2.0/(in_features+out_features))**0.5 #sigma^2 = 2 / (din + dout).并且记得好习惯是写2.0
        nn.init.trunc_normal_(self.weight,mean=0.0,std=std,a=-3*std,b=3*std) #据说先初始化为empty再赋初值效果更好
    def forward(self,x:torch.Tensor)->torch.Tensor:
        return torch.einsum("...i, oi -> ...o", x, self.weight) #x@self.weight.T
class Embedding(nn.Module):
    def __init__(self,num_embeddings:int,embedding_dim:int,device=None,dtype=None):
        super().__init__()
        self.weight=nn.Parameter(torch.empty(num_embeddings,embedding_dim,device=device,dtype=dtype))
        std=1.0
        nn.init.trunc_normal_(self.weight,mean=0.0,std=std,a=-3*std,b=3*std)
    def forward(self,token_ids:torch.Tensor)->torch.Tensor:
        return self.weight[token_ids]
def scaled_dot_product_attention(
    Q:torch.Tensor,
    K:torch.Tensor,
    V:torch.Tensor,
    mask:torch.Tensor=None
)->torch.Tensor:
    d_k=Q.shape[-1]
    # Q @ K.mT / sqrt(d_k)
    scores=torch.einsum('...nk, ...mk-> ...nm', Q, K)/math.sqrt(d_k) #K.mT:只交换最后两个维度
    if mask is not None:
        scores=scores.masked_fill(mask==False,float("-inf")) #把掩码为False的全部改为负无穷
    prob=softmax(scores,dim=-1)
    output=torch.einsum("...nm, ...mk-> ...nk", prob, V) #prob@V
    return output
def softmax(x:torch.Tensor,dim:int=-1)->torch.Tensor:
    x_max=torch.max(x,dim=dim,keepdim=True).values #x_max里面是每一行的最大值
    x_stable=x-x_max #这两行其实不会改变结果，因为e指数上面同时减去常数之后比例不变，但是能防止出现inf
    exp_x=torch.exp(x_stable)
    sum_exp=torch.sum(exp_x,dim=dim,keepdim=True)
    return exp_x/sum_exp #会在对应位置上面相除
class RotaryPositionalEmbedding(nn.Module):
    def __init__(self,theta:float,d_k:int,max_seq_len:int,device=None):
        super().__init__()
        powers=torch.arange(0,d_k,2,device=device).float()/d_k #torch.arange和range(start,end,step)用法类似，优点是支持浮点数
        freq=1.0/(theta**powers)
        i=torch.arange(0,max_seq_len,1,device=device).float()
        theta_matrix=torch.outer(i,freq)
        self.register_buffer("cos_cached",theta_matrix.cos(),persistent=False)
        self.register_buffer("sin_cached",theta_matrix.sin(),persistent=False)
    def forward(self,x:torch.Tensor,token_positions:torch.Tensor)->torch.Tensor:
        #self.cos_cached.shape()是[max_seq_len,d_k/2]的，token_positions.shape()是[B,seq_len]的
        #PyTorch 的高级索引（Advanced Indexing）会把 token_positions 中的每个位置数字，替换成 self.cos_cached 中对应的那一行向量
        cos=self.cos_cached[token_positions] 
        sin=self.sin_cached[token_positions]
        #当x是(B,H,S,D),cos是(B,S,D)的时候需要补充为(B,1,S,D)
        if x.ndim==4 and cos.ndim==3: #ndim指维数
            cos=cos.unsqueeze(1)
            sin=sin.unsqueeze(1)
        cos = cos.to(x.dtype)
        sin = sin.to(x.dtype)
        x_even=x[...,0::2] #最后一个维度从0开始每次加2，即取出所有偶数
        x_odd=x[...,1::2] ##最后一个维度从1开始每次加2，即取出所有奇数
        output=torch.empty_like(x)
        output[...,0::2]=cos*x_even-sin*x_odd
        output[...,1::2]=sin*x_even+cos*x_odd #把(x_even,x_odd)当作一个二维坐标(cos t,sin t),用和角公式
        return output
class RMSNorm(nn.Module):
    def __init__(self,d_model:int,eps:float=1e-5,device=None,dtype=None):
        super().__init__()
        self.weight=nn.Parameter(torch.ones(d_model,device=device,dtype=dtype))
        self.eps=eps
    def forward(self,x:torch.Tensor)->torch.Tensor:
        #Note: Remember to upcast your input to torch.float32 before performing the normalization
        in_type=x.dtype
        x_float=x.to(torch.float32)
        #先算平方的平均(mean square),再算均方根(Root Mean Square)
        ms=x_float.pow(2).mean(dim=-1,keepdim=True)
        rms=torch.sqrt(ms+self.eps)
        result=(x_float/rms)*self.weight
        #(and later downcast to the original dtype)
        return result.to(in_type)
class CausalSelfAttention(nn.Module): #其实是CausalMultiHeadSelfAttention
    def __init__(self,d_model:int,num_heads:int,seq_len:int,theta:float|None,device=None,dtype=None):
        super().__init__()
        self.d_model=d_model
        self.num_heads=num_heads
        self.d_k=d_model//num_heads
        self.weightq=Linear(d_model,d_model,device=device,dtype=dtype)
        self.weightk=Linear(d_model,d_model,device=device,dtype=dtype)
        self.weightv=Linear(d_model,d_model,device=device,dtype=dtype)
        self.output_weight=Linear(d_model,d_model,device=device,dtype=dtype)
        if theta is not None and seq_len is not None:
            self.RoPE=RotaryPositionalEmbedding(theta,self.d_k,seq_len,device)
        else:
            self.RoPE=None
    def forward(self,x:torch.Tensor,token_position:torch.Tensor=None):
        #self.weightq是矩阵Wq,而self.weightq(x)是矩阵Q=x*Wq
        s=x.shape[-2] #这样无论x是[B,S,D]还是[B,h,S,d_k]都兼容
        q,k,v=self.weightq(x),self.weightk(x),self.weightv(x) #先做矩阵乘法
        q=rearrange(q,"... s (h d_k) -> ... h s d_k",h=self.num_heads) #再分配多头
        k=rearrange(k,"... s (h d_k) -> ... h s d_k",h=self.num_heads)
        v=rearrange(v,"... s (h d_k) -> ... h s d_k",h=self.num_heads)
        if self.RoPE is not None:
            if token_position is None: ##什么时候token_position不是None???
                batch_size=x.shape[:-2:1] #这样无论x是[B,S,D]还是[B,h,S,d_k]都兼容
                token_position=torch.arange(0,s,1,device=x.device).expand(*batch_size,s)
            q=self.RoPE(q,token_position)
            k=self.RoPE(k,token_position)
        mask=torch.tril(torch.ones(s,s,device=x.device,dtype=torch.bool))
        attention_out=scaled_dot_product_attention(q,k,v,mask)
        attention_out=rearrange(attention_out,"... h s d -> ... s (h d)")
        output=self.output_weight(attention_out)
        return output
def SiLU(x:torch.Tensor) -> torch.Tensor:
    return x*torch.sigmoid(x)
class SwiGLU(nn.Module):
    def __init__(self,d_model:int,d_ff:int,device=None,dtype=None):
        super().__init__()
        #w1,w3升维，w2降维
        self.w1=Linear(d_model,d_ff,device=device,dtype=dtype)
        self.w3=Linear(d_model,d_ff,device=device,dtype=dtype)
        self.w2=Linear(d_ff,d_model,device=device,dtype=dtype)
    def forward(self,x:torch.Tensor)->torch.Tensor:
        gate=self.w1(x)
        signal=self.w3(x)
        return self.w2(SiLU(gate)*signal)
def ReLU(x: torch.Tensor) -> torch.Tensor:
    return torch.maximum(x, torch.tensor(0.0, device=x.device, dtype=x.dtype)) #torch.tensor(0.0, device=x.device, dtype=x.dtype)的意思是给0.0这个数torch.Tensor的身份
class TraditionalFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int, device=None, dtype=None):
        super().__init__()
        # w1 升维，w2 降维
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(ReLU(self.w1(x)))
class TransformerBlock(nn.Module):
    def __init__(self,d_model:int,num_heads:int,seq_len:int,theta:float|None,d_ff:int,device=None,dtype=None,use_rms_norm:bool=True,norm_mode:str="pre",ffn_type:str="swiglu"):
        super().__init__()
        if use_rms_norm:
            self.norm1=RMSNorm(d_model=d_model,device=device,dtype=dtype)
        else:
            self.norm1 = nn.Identity()
        self.attention=CausalSelfAttention(d_model,num_heads,seq_len,theta,device,dtype)
        if use_rms_norm:
            self.norm2=RMSNorm(d_model=d_model,device=device,dtype=dtype)
        else:
            self.norm2 = nn.Identity()
        if ffn_type == "swiglu":
            self.ffn = SwiGLU(d_model,d_ff,device,dtype)
        else:
            self.ffn = TraditionalFFN(d_model, d_ff, device, dtype)
        self.norm_mode=norm_mode
    def forward(self,x:torch.Tensor,token_position:torch.Tensor):
        if self.norm_mode == "pre":
            x = x+self.attention(self.norm1(x),token_position) #这是第一层：Norm+CausalMultiHeadSelfAttention
            x = x+self.ffn(self.norm2(x)) #这是第二层：Norm+SwiGLU
        else:
            x = self.norm1(x+self.attention(x, token_position))
            x = self.norm2(x+self.ffn(x))
        return x
class TransformerLM(nn.Module):
    def __init__(self,vocab_size:int,seq_len:int,num_layers:int,d_model:int,num_heads:int,d_ff:int,theta:float|None,device=None,dtype=None,use_rms_norm:bool=True,norm_mode:str="pre",ffn_type:str="swiglu"):
        super().__init__()
        #1.token_embedding层
        self.token_embedding=Embedding(vocab_size,d_model,device,dtype)
        #2.num_layers层TransformerBlock
        self.layers=nn.ModuleList([TransformerBlock(d_model,num_heads,seq_len,theta,d_ff,device,dtype,use_rms_norm,norm_mode,ffn_type) for _ in range(num_layers)])
        #3.norm层（归一化）
        if use_rms_norm:
            self.norm=RMSNorm(d_model=d_model,device=device,dtype=dtype)
        else:
            self.norm = nn.Identity()
        #4.linear层(output_embedding)
        self.output_embedding=Linear(d_model,vocab_size,device,dtype)
    def forward(self,token_ids:torch.Tensor)->torch.Tensor:
        b,s=token_ids.shape
        token_position=torch.arange(0,s,1,device=token_ids.device).expand(b,s) #Transformer层里面RoPE的准备工作
        #1.token_embedding层
        x=self.token_embedding(token_ids)
        #2.num_layers层TransformerBlock
        for layer in self.layers:
            x=layer(x,token_position)
        #3.norm层（归一化）
        x=self.norm(x)
        #4.linear层(output_embedding)
        x=self.output_embedding(x)
        return x

