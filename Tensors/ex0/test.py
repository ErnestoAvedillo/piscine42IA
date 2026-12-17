"""
Tests the describe function with a sample torch tensor
"""
import torch
from first_tensor import describe

def main():
    x = torch.tensor([[1, 2, 3], [4, 5, 6]])
    describe(x)
    print(x)


if __name__ == "__main__":
    main()