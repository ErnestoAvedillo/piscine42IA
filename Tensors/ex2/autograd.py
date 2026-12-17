"""
Autograd example for Tensors
"""
import torch
def gradient_at(x:torch.Tensor) -> float:
    pendiente, = x.backward()

