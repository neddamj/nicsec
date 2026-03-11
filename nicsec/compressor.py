import torch
from typing import Dict, List, Optional, Sequence

from diffjpeg.diffjpeg import DiffJPEG
from load_compression_models import (
    my_bmshj2018_factorized,
    my_bmshj2018_factorized_relu,
    my_bmshj2018_hyperprior,
    my_mbt2018,
    my_mbt2018_mean,
    my_cheng2020_anchor,
    my_cheng2020_attn,
    my_elic2022_chandelier,
)


def _normalize_compressed_streams(strings: Sequence) -> List[List[bytes]]:
    if not isinstance(strings, (list, tuple)):
        raise ValueError("Expected compressed strings to be a list or tuple.")

    if not strings:
        return []

    if all(isinstance(item, (bytes, bytearray)) for item in strings):
        return [[bytes(item) for item in strings]]

    streams = []
    for stream in strings:
        if not isinstance(stream, (list, tuple)):
            raise ValueError("Each compressed stream must be a list or tuple.")
        streams.append([bytes(item) for item in stream])
    return streams


def _flatten_compressed_streams(strings: Sequence) -> List[bytes]:
    streams = _normalize_compressed_streams(strings)
    if not streams:
        return []

    batch_size = len(streams[0])
    for stream in streams:
        if len(stream) != batch_size:
            raise ValueError("Compressed streams must have the same batch length.")

    return [b"".join(stream[i] for stream in streams) for i in range(batch_size)]


class ElicChandelierAdapter:
    def __init__(self, checkpoint_path: str, device: str = "cpu") -> None:
        self.model = my_elic2022_chandelier(checkpoint_path=checkpoint_path).eval().to(torch.float32).to(device)

    def __call__(self, x: torch.Tensor):
        return self.model(x)

    def compress(self, x: torch.Tensor) -> Dict:
        return self.model.compress(x)

    def decompress(self, x_hat: List, shape: List) -> torch.Tensor:
        return self.model.decompress(x_hat, shape)

    def compress_bytes(self, x: torch.Tensor) -> List[bytes]:
        with torch.no_grad():
            return _flatten_compressed_streams(self.compress(x)["strings"])

    def compress_till_rounding(self, x: torch.Tensor) -> Dict:
        y = self.model.g_a(x)
        side_params, z_residual = self._hyper_side_params(y)
        y_residuals = self._channel_group_residuals(y, side_params)
        return {"y_hat": y_residuals + [z_residual], "median": []}

    def _hyper_side_params(self, y: torch.Tensor):
        hyper_latent_codec = self.model.latent_codec["hyper"]
        z = hyper_latent_codec.h_a(y)
        medians = hyper_latent_codec.entropy_bottleneck._get_medians().detach()
        medians = self._expand_to_input(medians, z)
        z_residual = z - medians

        z_strings = hyper_latent_codec.entropy_bottleneck.compress(z)
        z_hat = hyper_latent_codec.entropy_bottleneck.decompress(z_strings, z.size()[-2:])
        side_params = hyper_latent_codec.h_s(z_hat)
        return side_params, z_residual

    def _channel_group_residuals(self, y: torch.Tensor, side_params: torch.Tensor) -> List[torch.Tensor]:
        channel_groups = self.model.latent_codec["y"]
        y_groups = y.split(channel_groups.groups, dim=1)
        y_hat_groups = []
        residuals = []

        for group_index, y_group in enumerate(y_groups):
            params = channel_groups._get_ctx_params(group_index, side_params, y_hat_groups)
            group_residuals, y_hat = self._checkerboard_residuals(channel_groups[f"y{group_index}"], y_group, params)
            residuals.extend(group_residuals)
            y_hat_groups.append(y_hat)

        return residuals

    def _checkerboard_residuals(self, checkerboard_codec, y: torch.Tensor, side_params: torch.Tensor):
        y_chunks = checkerboard_codec.unembed(y)
        side_chunks = checkerboard_codec.unembed(side_params)
        y_hat_chunks = torch.zeros_like(y_chunks)
        residuals = []

        for chunk_index in range(2):
            y_context = checkerboard_codec.unembed(
                checkerboard_codec.context_prediction(checkerboard_codec.embed(y_hat_chunks))
            )[chunk_index]
            if chunk_index == 0:
                y_context = checkerboard_codec._mask_all(y_context)

            params = checkerboard_codec.entropy_parameters(
                checkerboard_codec.merge(y_context, side_chunks[chunk_index])
            )
            means, _ = self._gaussian_parameters(checkerboard_codec.latent_codec["y"], params)
            residual = y_chunks[chunk_index] - means
            residuals.append(residual)
            y_hat_chunks[chunk_index] = torch.round(residual) + means

        return residuals, checkerboard_codec.embed(y_hat_chunks)

    @staticmethod
    def _gaussian_parameters(latent_codec, params: torch.Tensor):
        scales, means = latent_codec._chunk(params)
        return means, scales

    @staticmethod
    def _expand_to_input(offsets: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        shape = [1, offsets.size(0)] + [1] * (x.dim() - 2)
        return offsets.reshape(shape).expand(x.size(0), offsets.size(0), *x.shape[2:])


class NeuralCompressor:
    def __init__(
            self,
            model_id: str,
            quality_factor: int = 2,
            device: str = 'cpu',
            checkpoint_path: Optional[str] = None,
            ) -> None:
        if model_id == "my_elic2022_chandelier":
            if not checkpoint_path:
                raise ValueError("checkpoint_path is required for my_elic2022_chandelier.")
            self.model = ElicChandelierAdapter(checkpoint_path=checkpoint_path, device=device)
            return

        model_loaders = {
            'my_bmshj2018_factorized_relu': lambda: my_bmshj2018_factorized_relu(quality=quality_factor, pretrained=True),
            'my_bmshj2018_factorized': lambda: my_bmshj2018_factorized(quality=quality_factor, pretrained=True),
            'my_bmshj2018_hyperprior': lambda: my_bmshj2018_hyperprior(quality=quality_factor, pretrained=True),
            'my_mbt2018': lambda: my_mbt2018(quality=quality_factor, pretrained=True),
            'my_mbt2018_mean': lambda: my_mbt2018_mean(quality=quality_factor, pretrained=True),
            'my_cheng2020_anchor': lambda: my_cheng2020_anchor(quality=quality_factor, pretrained=True),
            'my_cheng2020_attn': lambda: my_cheng2020_attn(quality=quality_factor, pretrained=True),
        }

        if model_id not in model_loaders:
            raise ValueError(f"Unknown neural compressor model_id: {model_id}")

        self.model = model_loaders[model_id]().train().to(torch.float32).to(device)

    def __call__(self, x: torch.Tensor):
        return self.model(x)

    def compress(self, x: torch.Tensor) -> Dict:
        return self.model.compress(x)

    def decompress(self, x_hat: List, shape: List) -> torch.Tensor:
        return self.model.decompress(x_hat, shape)

    def compress_bytes(self, x: torch.Tensor) -> List[bytes]:
        with torch.no_grad():
            return _flatten_compressed_streams(self.compress(x)["strings"])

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

    def compress_bytes(self, x: torch.Tensor) -> List[bytes]:
        return _flatten_compressed_streams(self.compress(x)["strings"])

    def compress_till_rounding(self, x: torch.Tensor) -> Dict:
        return self.jpeg.compress_till_rounding(x)
