import math
def learning_rate_schedule(iter:int, max_lr:float, min_lr:float, warmup_iters:int, cos_iters:int):
    ###注意lr是float啊啊啊，不是int###
    #warmup阶段线性增长，从0增加到max_lr
    if iter < warmup_iters:
        return iter*(max_lr/warmup_iters)
    #退火阶段取min_lr
    if iter > cos_iters:
        return min_lr
    #中间用余弦函数
    ratio = (iter-warmup_iters)/(cos_iters-warmup_iters)
    coeff = 0.5*(1+math.cos(math.pi*ratio))
    return min_lr + coeff*(max_lr-min_lr)
