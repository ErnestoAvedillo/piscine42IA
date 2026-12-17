"""
Prrints a description of a torch tensor including its values, shape, dimensions, dtype, and device.
"""
import torch


def describe(x: "torch.Tensor") -> None:
    print("Values:")
    print(x)
    print("Shape:", x.shape)
    print("Dimensions:", x.ndimension())
    print("Dtype:", x.dtype)
    print("Device:", x.device)

