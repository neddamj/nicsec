import pytest
import torch

from nicsec import compressor


class _FakeModel:
    def __init__(self, calls):
        self.calls = calls

    def train(self):
        self.calls.append("train")
        return self

    def to(self, value):
        self.calls.append(("to", value))
        return self


def test_neural_compressor_constructs_only_the_requested_loader(monkeypatch):
    calls = []

    def selected_loader(*, quality, pretrained):
        calls.append(("selected", quality, pretrained))
        return _FakeModel(calls)

    def unrelated_loader(**kwargs):
        raise AssertionError("an unrelated neural model was constructed")

    monkeypatch.setattr(compressor, "my_mbt2018_mean", selected_loader)
    for loader_name in compressor._MODEL_LOADER_NAMES.values():
        if loader_name != "my_mbt2018_mean":
            monkeypatch.setattr(compressor, loader_name, unrelated_loader)

    adapter = compressor.NeuralCompressor(
        "my_mbt2018_mean", quality_factor=6, device="cpu"
    )

    assert calls[0] == ("selected", 6, True)
    assert calls.count("train") == 2
    assert calls[-2:] == [("to", torch.float32), ("to", "cpu")]
    assert adapter.model.__class__ is _FakeModel
    assert adapter.model_identity == {
        "requested_model_id": "my_mbt2018_mean",
        "loaded_class": f"{_FakeModel.__module__}.{_FakeModel.__qualname__}",
    }


def test_neural_compressor_rejects_unknown_model_before_loading(monkeypatch):
    def unexpected_loader(**kwargs):
        raise AssertionError("unknown model IDs must not invoke a loader")

    for loader_name in compressor._MODEL_LOADER_NAMES.values():
        monkeypatch.setattr(compressor, loader_name, unexpected_loader)

    with pytest.raises(ValueError, match="Unknown neural compression model_id"):
        compressor.NeuralCompressor("not-a-model")

