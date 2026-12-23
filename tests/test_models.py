import pytest
import torch

from cifar10.models import build_model, count_parameters


@pytest.mark.parametrize(
    ("name", "expected"), [("resnet9", 6_573_130), ("linear", 30_730)]
)
def test_parameter_count(name: str, expected: int) -> None:
    assert count_parameters(build_model(name)) == expected


@pytest.mark.parametrize("name", ["resnet9", "linear"])
def test_logit_shape(name: str) -> None:
    assert build_model(name)(torch.randn(2, 3, 32, 32)).shape == (2, 10)


def test_resnet9_stage_shapes() -> None:
    expected = {
        "prep": (64, 32, 32),
        "layer1": (128, 16, 16),
        "res1": (128, 16, 16),
        "layer2": (256, 8, 8),
        "layer3": (512, 4, 4),
        "res2": (512, 4, 4),
        "pool": (512, 1, 1),
        "flatten": (512,),
        "fc": (10,),
    }
    x = torch.randn(2, 3, 32, 32)
    for name, stage in build_model("resnet9").named_children():
        x = stage(x)
        assert x.shape[1:] == expected[name], name


def test_unknown_model() -> None:
    with pytest.raises(ValueError, match="unknown model"):
        build_model("vgg")
