import torch
from typing import Dict, List

if __package__:
    from .diffjpeg.diffjpeg import DiffJPEG
    from .load_compression_models import (
        my_bmshj2018_factorized,
        my_bmshj2018_factorized_relu,
        my_bmshj2018_hyperprior,
        my_mbt2018,
        my_mbt2018_mean,
        my_cheng2020_anchor,
        my_cheng2020_attn,
    )
else:
    from diffjpeg.diffjpeg import DiffJPEG
    from load_compression_models import (  # noqa: F401 - loaders are looked up by name
        my_bmshj2018_factorized,
        my_bmshj2018_factorized_relu,
        my_bmshj2018_hyperprior,
        my_mbt2018,
        my_mbt2018_mean,
        my_cheng2020_anchor,
        my_cheng2020_attn,
    )

_MODEL_LOADER_NAMES = {
    'my_bmshj2018_factorized_relu': 'my_bmshj2018_factorized_relu',
    'my_bmshj2018_factorized': 'my_bmshj2018_factorized',
    'my_bmshj2018_hyperprior': 'my_bmshj2018_hyperprior',
    'my_mbt2018': 'my_mbt2018',
    'my_mbt2018_mean': 'my_mbt2018_mean',
    'my_cheng2020_anchor': 'my_cheng2020_anchor',
    'my_cheng2020_attn': 'my_cheng2020_attn',
}


class NeuralCompressor:
    def __init__(
            self,
            model_id: str,
            quality_factor: int = 2,
            device: str = 'cpu',
            checkpoint_path: str | None = None,
            ) -> None:
        try:
            loader_name = _MODEL_LOADER_NAMES[model_id]
        except KeyError:
            supported = ', '.join(sorted(_MODEL_LOADER_NAMES))
            raise ValueError(
                f"Unknown neural compression model_id {model_id!r}; "
                f"expected one of: {supported}"
            ) from None

        # Resolve the symbol at construction time so tests and callers can
        # replace one loader without constructing unrelated pretrained models.
        loader = globals()[loader_name]
        loader_kwargs = {"quality": quality_factor, "pretrained": True}
        if checkpoint_path is not None:
            loader_kwargs["checkpoint_path"] = checkpoint_path
        self.model = loader(**loader_kwargs).train().train().to(torch.float32).to(device)
        self.model_identity = {
            "requested_model_id": model_id,
            "loaded_class": f"{type(self.model).__module__}.{type(self.model).__qualname__}",
        }

    def __call__(self, x: torch.Tensor):
        return self.model(x)

    def compress(self, x: torch.Tensor) -> Dict:
        return self.model.compress(x)

    def decompress(self, x_hat: List, shape: List) -> torch.Tensor:
        return self.model.decompress(x_hat, shape)

    def compress_till_rounding(self, x: torch.Tensor) -> Dict:
        return self.model.compress_till_rounding(x)

class JpegCompressor:
    def __init__(
            self,
            differentiable: bool = True,
            quality_factor: int = 80,
            image_size: int = 256,
            device: str = 'cpu'
            ) -> None:
        self.jpeg = DiffJPEG(
            height=image_size,
            width=image_size,
            differentiable=differentiable,
            quality=quality_factor,
        ).to(device)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.jpeg(x)

    def compress(self, x: torch.Tensor) -> Dict:
        return self.jpeg.compress(x)

    def decompress(self, x_hat: List, shape: List) -> torch.Tensor:
        return self.jpeg.decompress(x_hat, shape)

    def compress_till_rounding(self, x: torch.Tensor) -> Dict:
        return self.jpeg.compress_till_rounding(x)
