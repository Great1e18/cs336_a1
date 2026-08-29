import torch
import math
class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        defaults = {"lr":lr, "betas":betas, "eps":eps, "weight_decay":weight_decay}
        super().__init__(params, defaults)
    @torch.no_grad()
    def step(self):
        for group in self.param_groups: #self.param_groups是一个List，每个元素都是一个列表
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if len(state) == 0: #做状态初始化
                    state["t"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                state["t"]+=1
                t = state["t"]
                m = state["m"]
                v = state["v"]
                # m = beta1 * m + (1 - beta1) * g
                m.mul_(beta1).add_(g, alpha=1-beta1) #有"_"的是原地修改
                # v = beta2 * v + (1 - beta2) * g^2
                v.mul_(beta2).addcmul_(g, g, value=1-beta2) #addcmul里面的c代表逐元素相乘
                ###.addcmul_记得加上_才是原地修改！！！###
                # 计算偏差校正后的学习率，消除初始值为 0 带来的偏移
                step_size = lr*math.sqrt(1-beta2**t)/(1-beta1**t)
                # 更新参数：theta = theta - alpha_t * m / (sqrt(v) + eps)
                denom = v.sqrt().add_(eps) #后面的add_会在v.sqrt()上面原地修改，能节省一部分空间并且不会修改到v
                p.addcdiv_(m, denom, value=-step_size) #记得是梯度下降，系数前面要加上负号
                # theta = theta - alpha * lambda * theta
                p.mul_(1.0-lr*weight_decay)
@torch.no_grad()
def gradient_clipping(parameter, max_norm:float):
    params_with_grad = [p for p in parameter if p.grad is not None]
    if not params_with_grad:
        return
    total_norm = 0.0
    for p in params_with_grad:
        param_norm = torch.norm(p.grad, p=2).item()
        total_norm += param_norm**2
    total_norm = total_norm**0.5
    if total_norm>max_norm:
        eps = 1e-6
        coeff = max_norm/(total_norm+eps)
        for p in params_with_grad:
            p.grad.mul_(coeff)

