import torch
def cross_entropy(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    #logits: [B,S,vocab_size], target: [B,S], target.unsqueeze(-1): [B,S,1]
    m = torch.max(logits, dim=-1, keepdim=True).values #m: [B,S,1]
    target_logits = torch.gather(input=logits, dim=-1, index=target.unsqueeze(-1)).squeeze(-1)
    shifted_logits = logits - m
    m = m.squeeze(-1) #m:[B,S]
    log_sum_exp = m + torch.log(torch.sum(torch.exp(shifted_logits), dim=-1)) #log_sum_exp:[B,S]
    loss = log_sum_exp - target_logits #loss:[B,S]
    return torch.mean(loss) #返回值为0维张量（标量），求所有数的平均值

