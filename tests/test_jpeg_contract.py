import hashlib

import torch

from nicsec.compressor import NeuralCompressor
from nicsec.diffjpeg.diffjpeg import DiffJPEG


def test_fixed_cpu_jpeg_tensor_has_stable_bitstream_contract():
    source = torch.linspace(0, 1, steps=3 * 16 * 16, dtype=torch.float32).reshape(1, 3, 16, 16)
    compressor = DiffJPEG(height=16, width=16, differentiable=True, quality=6)

    compressed = compressor.compress(source)

    assert isinstance(compressed["strings"], list)
    assert len(compressed["strings"]) == 1
    assert len(compressed["strings"][0]) == 1
    assert compressed["shape"] == [4, 1, 1]
    assert hashlib.sha256(compressed["strings"][0][0]).hexdigest() == (
        "c76f7ab5b2b6a1f4e5a8ad674f935071c75179da4a1f346f8caee4b9bb852ce1"
    )

    decompressed = compressor.decompress(compressed["strings"], compressed["shape"])
    assert decompressed["x_hat"].shape == source.shape
    assert torch.isfinite(decompressed["x_hat"]).all()

    before_rounding = compressor.compress_till_rounding(source)
    assert before_rounding["median"] == [[4, 1, 1]]
    assert before_rounding["y_hat"][0].shape == (1, 6, 8, 8)


def test_neural_compressor_forwards_the_existing_compressor_contract():
    class FakeModel:
        def __call__(self, tensor):
            return {"x_hat": tensor + 1}

        def compress(self, tensor):
            return {"strings": [[b"fake"]], "shape": [1, 1]}

        def decompress(self, strings, shape):
            return {"x_hat": torch.ones(1, 3, 2, 2)}

        def compress_till_rounding(self, tensor):
            return {"y_hat": [tensor], "median": [[1, 1]]}

    adapter = object.__new__(NeuralCompressor)
    adapter.model = FakeModel()
    source = torch.zeros(1, 3, 2, 2)

    assert torch.equal(adapter(source)["x_hat"], torch.ones_like(source))
    assert adapter.compress(source) == {"strings": [[b"fake"]], "shape": [1, 1]}
    assert adapter.decompress([[b"fake"]], [1, 1])["x_hat"].shape == source.shape
    assert adapter.compress_till_rounding(source)["y_hat"][0] is source
