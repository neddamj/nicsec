# Research inputs

The [CPU quickstart](../../README.md#cpu-quickstart) uses only synthetic JSON. The steps below apply to the reference checks and the research configs. Dataset and checkpoint files belong in local storage.

## Set up the research environment

From the repository root on Linux, create and activate the pinned environment:

```bash
conda env create -f environment.yml
conda activate compress
python -m pytest -q
```

[`environment.yml`](../../environment.yml) defines the install. [`environment-reference-linux-64.yml`](../../environment-reference-linux-64.yml) records the full reference environment. The default tests check the fixture metadata and any reference dataset files present locally. Tests do not download research inputs.

## Datasets

Paths in this table are relative to the repository root. The reference manifest lists exact files for the reference checks. Each dataset provider sets its access and redistribution terms.

| Dataset | Source and local layout |
| --- | --- |
| Kodak | Get the original PNGs from the [Kodak Lossless True Color Image Suite](https://r0k.us/graphics/kodak/). Put them in `data/kodak/`. The reference checks record `kodim01.png` and `kodim02.png`. |
| Imagenette | Get the full-size Imagenette2 archive from [fastai](https://github.com/fastai/imagenette#imagenette). Keep its `train/` class directories under `data/imagenette2/`. The manifest lists the eight reference images. |
| DocVQA | Request the original images from [DocVQA](https://site.docvqa.org/datasets/docvqa). The legacy swapping configs expect six repository-specific pairs under `data/docvqa/train/`, named `1.png` through `6.png` and `1_edit.png` through `6_edit.png`. The exact selection and edits require the authors' prepared files. Use the manifest hashes to verify an archive supplied by the authors. |
| CelebA | Get the aligned images and `list_eval_partition.txt` from the [CelebA project](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html). Put the partition file in `data/celeba/` and the aligned images in `data/celeba/img_align_celeba/`. The JPEG study uses the training partition. |
| SVHN | Get [SVHN Format 1](https://ufldl.stanford.edu/housenumbers/) for full images and bounding boxes. The JPEG study expects the training PNGs and `digitStruct.mat` in `data/svhn_full/train_extracted/train/`. |
| WIDER FACE | Get images and annotations from the [WIDER FACE project](https://shuoyang1213.me/WIDERFACE/). The existing `WiderFaceDataset` loader uses the `wider_face` dataset through Hugging Face Datasets. The reference manifest has no WIDER FACE entries. |
| BCSD and ImageNet | These are paper datasets. See the [BCSD author repository](https://github.com/saifkhichi96/bcsd) and [ImageNet download page](https://www.image-net.org/download.php). The reference test manifest does not identify the paper's exact cases for these datasets. |

The JPEG bitrate study uses CelebA, SVHN, and DocVQA paths relative to its [JSON config](../configs/jpeg_bitrate_study.json). Saved case manifests record the SHA-256 hashes of the images and annotations used in a run.

## Checkpoints

The neural reference test requires [the CompressAI `mbt2018-mean` quality 6 checkpoint](https://compressai.s3.amazonaws.com/models/v1/mbt2018-mean-6-a19628ab.pth.tar). Its full SHA-256 is `a19628aba19732125e02caf5c38e233edbe2a641145a5b1779c51f4527f51dd6`. Put the unchanged file in the PyTorch hub cache under `checkpoints/`. `python -c 'import torch; print(torch.hub.get_dir())'` prints the cache root. The verification command also accepts `--checkpoint-root` pointing directly to a local directory of checkpoint files.

The [model loader](../load_compression_models.py) lists CompressAI checkpoint URLs by model, training metric, and quality. For a config that supplies a checkpoint path, record that file's SHA-256 and use `python -m nicsec validate` to check it. The current reference manifest does not identify the paper's exact ELIC, TCM, or DCAE checkpoints.

The optional perceptual study takes a local Qwen2.5-VL snapshot through `prepare --vlm-model`. The original study used [revision `66285546d2b821cf421d4f5eb2576359d3770cd3`](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/tree/66285546d2b821cf421d4f5eb2576359d3770cd3). Supply `--vlm-python` if the model dependencies are in a separate Python environment. The study records the snapshot revision and file hashes in its evaluation metadata.

## Verify the reference inputs

From the repository root with the reference environment active, run:

```bash
python -m nicsec.baseline_capture verify \
  --manifest tests/fixtures/phase0/reference_manifest.json
```

The command reports missing files and SHA-256 mismatches. For individual files, compare `sha256sum FILE` with the matching entry in the [reference manifest](../../tests/fixtures/phase0/reference_manifest.json). To copy verified files into a new tree with the same relative paths, run:

```bash
python -m nicsec.baseline_capture prepare \
  --manifest tests/fixtures/phase0/reference_manifest.json \
  --output "$(mktemp -d)/nicsec-reference-inputs"
```

The historical fixture commands use `NICSEC_REPO` for the source checkout and `NICSEC_BASELINE` for the detached baseline checkout. The fixture results record the reference commit, runtime, inputs, and captured numerical values.

## Run the numerical reference checks

After verifying the inputs, check the live runtime and run the golden tests. The neural test uses the exact checkpoint listed above.

```bash
export NICSEC_TORCH_THREADS=96 NICSEC_TORCH_INTEROP_THREADS=96
python -m nicsec preflight \
  --manifest tests/fixtures/phase0/reference_manifest.json --device cuda:0
NICSEC_RUN_GOLDEN=1 python -m pytest -q -m golden
```

Preflight exits with code 4 when a runtime setting differs from the manifest. If an output differs, check the runtime, input hashes, and checkpoint hash before updating a fixture.

The neural golden test can report differences in low-order floating-point values and the raw tensor SHA-256. The recorded runs matched the saved PNG and encoded result fields. [Reference validation report](../../tests/fixtures/phase0/release_gate_report.json)

The paper describes multi-scale SSIM. The current code uses single-scale SSIM. The [saved reference table](paper_nic_reference.json) records the paper values. The original metric still needs confirmation for exact numerical reproduction.
