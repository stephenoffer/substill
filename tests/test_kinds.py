import pytest
import torch
from torch import nn

from substill import model_kind

transformers = pytest.importorskip("transformers")


def tiny_llama():
    cfg = transformers.LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
    )
    return transformers.LlamaForCausalLM(cfg)


class ToyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(10, 4)


class TinyLM(nn.Module):
    def __init__(self, out):
        super().__init__()
        self.embed, self.head = nn.Embedding(50, 8), nn.Linear(8, out)


def test_hugging_face_models():
    assert model_kind(tiny_llama()) == "language"
    vit = transformers.ViTConfig(
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        image_size=8,
        patch_size=4,
    )
    assert model_kind(transformers.ViTForImageClassification(vit)) == "vision"
    bert = transformers.DistilBertConfig(
        vocab_size=64, dim=16, n_layers=1, n_heads=2, hidden_dim=32
    )
    # An encoder classifier is not a generative language model: no measured defaults cover it.
    assert model_kind(transformers.DistilBertForSequenceClassification(bert)) is None
    tower = {"hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1}
    tower["num_attention_heads"] = 2
    clip = transformers.CLIPConfig(text_config=tower, vision_config=tower)
    assert model_kind(transformers.CLIPModel(clip)) is None  # text and vision towers


def test_vision_libraries_policies_and_plain_modules():
    torchvision = pytest.importorskip("torchvision")
    assert model_kind(torchvision.models.resnet18()) == "vision"
    assert model_kind(ToyPolicy()) == "policy"
    assert model_kind(nn.Sequential(nn.Conv2d(3, 4, 3), nn.Flatten())) == "vision"
    assert model_kind(TinyLM(50)) == "language"  # predicts its own vocabulary
    assert model_kind(TinyLM(2)) is None  # a text classifier
    assert model_kind(nn.Sequential(nn.Conv1d(2, 2, 3), nn.Linear(2, 2))) is None
    assert model_kind(nn.Linear(3, 3)) is None
    with torch.no_grad():
        assert model_kind(nn.Sequential()) is None
