import torch

from src.embedding import IResNet, ARCHS


def test_output_dimension():
    m = IResNet(ARCHS["r18"]).eval()
    with torch.no_grad():
        out = m(torch.randn(2, 3, 112, 112))
    assert out.shape == (2, 512)
