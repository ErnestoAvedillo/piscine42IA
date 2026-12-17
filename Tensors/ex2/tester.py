"""
"""
from tensor_ops import add_tensors, multiply_tensors, mean_tensor, reshape_tensor

def main():
    import torch
    x = torch.tensor([[1, 2, 3], [4, 5, 6]])
    y = torch.tensor([[7, 8, 9], [10, 11, 12]])
    z = add_tensors(x, y)
    print("Addition result:\n", z)
    w = multiply_tensors(x, y.T)
    print("Multiplication result:\n", w)
    m = mean_tensor(x)
    print("Mean result:\n", m)
    r = reshape_tensor(x, (3, 2))
    print("Reshape result:\n", r)
    s = reshape_tensor(y, (3, 2))
    print("Reshape result for y:\n", s)


if __name__ == "__main__":
    main()