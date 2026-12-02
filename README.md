# On Compressed Bitstream Collisions in Neural Image Compression

This repository contains the code for the AAAI paper of the same name. Two images form a bitstream collision when a compressor encodes them as identical bytes. The experiments compare how neural image compressors and JPEG respond to changes in a small part of an image.

## CPU quickstart

Use Python 3.12. From the root of a fresh clone, run:

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install .
python -m nicsec --help
python -m nicsec analyze examples/saved-result
```

The last command reads a bundled example and prints a JSON report. Look for `run_count` equal to `1` and a mean `patch_psnr` of `28.0`. The example uses synthetic data. This quickstart needs no GPU, PyTorch, dataset, or model checkpoint.

## Run the research code

Follow the [research guide](nicsec/docs/RESEARCH_INPUTS.md) to install the pinned Linux/CUDA environment, get the inputs, and run the paper's reference checks. Start with an experiment config in [`nicsec/configs/`](nicsec/configs/).

1. Check the config with `python -m nicsec validate --config CONFIG.json`. The CLI resolves input paths relative to the config file.
2. Use `python -m nicsec run patch-scramble` for **patch masking** or `python -m nicsec run patch-swap` for **patch swapping**. Pass the config with `--config` and a new output directory with `--output`.
3. Open `summary.csv` for one row per experiment. Use `python -m nicsec analyze OUTPUT_DIR` to see the run status and metrics together.

## Core files

| File in `nicsec/` | What it does |
| --- | --- |
| [patch_scramble.py](nicsec/patch_scramble.py) | Runs patch masking and measures changes to the patch and the whole image. |
| [patch_swap.py](nicsec/patch_swap.py) | Prepares the source and target patches, runs patch swapping, and measures the result. |
| [\_\_main\_\_.py](nicsec/__main__.py) | Implements `python -m nicsec`. It validates configs, sends experiments to workers, saves results, and reads them for `analyze`. |
| [run_patch_scramble_experiments.py](nicsec/run_patch_scramble_experiments.py) and [run_patch_swap_experiments.py](nicsec/run_patch_swap_experiments.py) | Launch each masking or swapping experiment in a separate process and collect its result and log. |
| [dataset.py](nicsec/dataset.py) | Loads Kodak, WIDER FACE, and SVHN images, with bounding boxes where available. |
| [compressor.py](nicsec/compressor.py) | Gives the experiments a common interface to JPEG and neural compressors. |
| [load_compression_models.py](nicsec/load_compression_models.py) | Selects neural model classes and loads their checkpoints. |
| [models.py](nicsec/models.py) | Adapts the neural architectures for use by the experiments. |
| [google_models.py](nicsec/google_models.py) | Defines the base neural compression architectures. |
| [entropy_models.py](nicsec/entropy_models.py) | Implements entropy models used to encode and decode neural bitstreams. |
| [diffjpeg/diffjpeg.py](nicsec/diffjpeg/diffjpeg.py) | Runs the local differentiable JPEG codec. |
| [bitrate.py](nicsec/bitrate.py) | Measures bits per pixel and checks whether the encoded streams match. |
| [baseline_capture.py](nicsec/baseline_capture.py) | Verifies reference inputs and runtime settings and compares saved runs. |

## Credits

The differentiable JPEG implementation is adapted from [DiffJPEG](https://github.com/mlomnitz/DiffJPEG).
