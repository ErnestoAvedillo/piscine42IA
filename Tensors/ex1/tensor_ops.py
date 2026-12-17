"""
Provides basic tensor operations using PyTorch.
"""
import torch

def add_tensors(a: "torch.Tensor", b: "torch.Tensor") -> "torch.Tensor":
    return a + b


def multiply_tensors(a: "torch.Tensor", b: "torch.Tensor") -> "torch.Tensor":
    return a @ b


def mean_tensor(a: "torch.Tensor") -> "torch.Tensor":
    return a.mean()


def reshape_tensor(a: "torch.Tensor", shape: "tuple") -> "torch.Tensor":
    try:
        return a.reshape(shape)
    except Exception as e:
        print(f"Error reshaping tensor: {e}")
        return a

