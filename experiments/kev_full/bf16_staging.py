"""Stage a bounded subset of frozen BF16 matrices on the GPU only while in use."""
import torch
from torch import nn
from torch.nn import functional as F


class StagedLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cpu_weight):
        ctx.save_for_backward(cpu_weight)
        return F.linear(x, cpu_weight.to(x.device))

    @staticmethod
    def backward(ctx, dy):
        (cpu_weight,) = ctx.saved_tensors
        return dy.matmul(cpu_weight.to(dy.device)), None


class StagedLinear(nn.Linear):
    def forward(self, x):
        return StagedLinearFunction.apply(x, self.weight)


def stage_frozen_mlp(model, gib):
    staged = 0
    for name, layer in reversed(list(model.lm.named_modules())):
        if staged >= gib * 2**30:
            break
        if ".mlp." not in name or not name.endswith(".base_layer") or type(layer) is not nn.Linear:
            continue
        if layer.weight.requires_grad or layer.bias is not None or layer.weight.dtype != torch.bfloat16:
            continue
        host_layer = StagedLinear(layer.in_features,layer.out_features,bias=False,device="meta")
        host_layer.weight = nn.Parameter(layer.weight.detach().cpu(),requires_grad=False)
        model.lm.set_submodule(name,host_layer)
        staged += host_layer.weight.numel()*host_layer.weight.element_size()
    if staged < gib * 2**30:
        raise RuntimeError(f"Only {staged} eligible bytes found")
    torch.cuda.empty_cache()
    return staged
