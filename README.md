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

## How the code fits together

- The CLI reads the JSON config, checks the inputs, and starts the run. [CLI source](nicsec/__main__.py)
- The compressor module selects JPEG or a neural model. The model loader locates and loads the neural checkpoint. [Compressor](nicsec/compressor.py) · [Model loader](nicsec/load_compression_models.py)
- The experiment modules calculate metrics for the changed patch and the whole image. [Patch masking](nicsec/patch_scramble.py) · [Patch swapping](nicsec/patch_swap.py)
- The CLI records the settings and results as JSON and summarizes the runs in CSV. Its `analyze` and `compare` commands use the saved records. [Result comparison](nicsec/baseline_capture.py)

## Credits

The differentiable JPEG implementation is adapted from [DiffJPEG](https://github.com/mlomnitz/DiffJPEG).
