# CNN Pruning and Fine-tuning on CIFAR-10

This project studies model pruning and fine-tuning on CIFAR-10 using PyTorch.

The project is based on an external `pytorch-cifar` repository. The original `pytorch-cifar` repository provides the CIFAR-10 training pipeline, model definitions, and basic training scripts. This project modifies the original `main.py` by adding group LASSO regularization to the loss function, then uses the trained checkpoints for pruning and fine-tuning experiments.

## Relationship to `pytorch-cifar`

The `pytorch-cifar` repository is not originally written by this project.

This project only modifies part of the original training code, especially `main.py`, to support group LASSO regularization. The rest of the training pipeline and model definitions still come from the original `pytorch-cifar` project.

To run this project, you need to first prepare the original `pytorch-cifar` repository, then replace or modify its `main.py` with the version provided in this project.

## Main Changes

The main changes in this project include:

- modifying the loss function in `main.py`
- adding group LASSO regularization
- supporting different regularization strengths through `--lambda-gl`
- supporting filter-level regularization through `--group-type filter`
- training VGG and ResNet models with group LASSO
- pruning filters or channels based on weight norms
- using `torch-pruning` for physical pruning
- fine-tuning the pruned models
- saving checkpoints, training history, loss curves, accuracy curves, and compression statistics

## Recommended Project Structure

If you do not upload the full `pytorch-cifar` repository to GitHub, the project can be organized like this:

```text
project/
├── README.md
├── pruning_finetune.ipynb
├── modified_main.py
└── checkpoint/
    ├── lambda_gl_0p0001_filter/
    ├── lambda_gl_0p001_filter/
    ├── lambda_gl_0p01_filter/
    ├── pruned_finetune/
    ├── ResNet18_lambda_gl_0p0001_pruned_finetune/
    ├── ResNet18_lambda_gl_0p001_pruned_finetune/
    ├── ResNet18_lambda_gl_0p01_pruned_finetune/
    ├── VGGlambda_gl_0p0001_filter/
    ├── VGGlambda_gl_0p001_filter/
    └── VGGlambda_gl_0p01_filter/
```

Here, `modified_main.py` refers to the modified version of `pytorch-cifar/main.py`.

If you want the repository to be directly runnable after cloning, you can also include the full `pytorch-cifar` folder:

```text
project/
├── README.md
├── pruning_finetune.ipynb
├── pytorch-cifar/
│   ├── main.py
│   ├── models/
│   └── ...
└── checkpoint/
```

However, because `pytorch-cifar` is an external repository, it is usually cleaner to either fork the original repository or ask users to clone it separately.

## Setup

First, clone or prepare the original `pytorch-cifar` repository.

Then replace its original `main.py` with the modified file from this project:

```bash
cp modified_main.py path/to/pytorch-cifar/main.py
```

If you are on Windows, you can also copy `modified_main.py` manually and rename it to `main.py` inside the `pytorch-cifar` folder.

## Requirements

Install the required packages:

```bash
pip install torch torchvision
pip install torch-pruning
pip install matplotlib
```

If running in Jupyter Notebook or Google Colab, you can install `torch-pruning` with:

```python
!pip install -U torch-pruning
```

## Training with Group LASSO

After replacing `main.py`, go into the `pytorch-cifar` folder:

```bash
cd path/to/pytorch-cifar
```

Then run training with group LASSO regularization:

```bash
python main.py --lambda-gl 1e-2 --group-type filter
python main.py --lambda-gl 1e-3 --group-type filter
python main.py --lambda-gl 1e-4 --group-type filter
```

Here:

- `--lambda-gl` controls the strength of group LASSO regularization
- `--group-type filter` applies regularization at the filter level

A larger `lambda-gl` usually encourages stronger filter sparsity, but it may also reduce model accuracy if the regularization is too strong.

## Checkpoints

The `checkpoint/` folder stores trained models and fine-tuned pruned models.

Example checkpoint folders include:

```text
lambda_gl_0p0001_filter/
lambda_gl_0p001_filter/
lambda_gl_0p01_filter/
VGGlambda_gl_0p0001_filter/
VGGlambda_gl_0p001_filter/
VGGlambda_gl_0p01_filter/
ResNet18_lambda_gl_0p0001_pruned_finetune/
ResNet18_lambda_gl_0p001_pruned_finetune/
ResNet18_lambda_gl_0p01_pruned_finetune/
```

These folders may contain files such as:

```text
ckpt_best.pth
pruned_finetuned_best.pth
pruned_finetuned_last.pth
history.pth
loss_curve.png
acc_curve.png
recuction_record.txt
```

The exact files may vary depending on the experiment.

## File Size Note

Checkpoint files such as `.pth` files may be too large for normal GitHub upload.

If the checkpoint folder is too large, do not upload it directly through the GitHub webpage. Instead, use one of the following methods:

1. Upload checkpoint files to Google Drive and provide the download link in this README.
2. Use Git LFS for large `.pth` files.
3. Upload only the code and notebook, and ask users to train the models themselves.

If checkpoints are not included in the repository, users should download them separately and place them under the project root:

```text
project/
├── README.md
├── pruning_finetune.ipynb
├── modified_main.py
└── checkpoint/
```

## Notebook Path Setup

The notebook needs to know where the external `pytorch-cifar` repository and checkpoint folder are located.

Example setup:

```python
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path.cwd()
CIFAR_ROOT = PROJECT_ROOT / "pytorch-cifar"

sys.path.append(str(CIFAR_ROOT))
os.chdir(str(CIFAR_ROOT))

from models import *
```

If the notebook is not in the same directory as `pytorch-cifar`, update `CIFAR_ROOT` manually.

For example:

```python
CIFAR_ROOT = Path("path/to/pytorch-cifar")
```

## Checkpoint Path Setup

Before loading a model, set the checkpoint path correctly.

Example:

```python
dir_load_path = "../checkpoint/lambda_gl_0p0001_filter/ckpt_best.pth"
```

or:

```python
dir_load_path = "../checkpoint/ResNet18_lambda_gl_0p01_pruned_finetune/pruned_finetuned_best.pth"
```

The exact checkpoint path depends on which model you want to load.

If the checkpoint path is wrong, the program will raise a file loading error.

## Pruning

The pruning process selects filters or channels based on weight norms.

Small-norm filters are treated as less important and are removed. This project uses `torch-pruning` to perform physical pruning, meaning the model architecture is actually changed instead of only setting weights to zero.

The notebook includes pruning code for VGG and ResNet18.

## Fine-tuning

After pruning, the pruned model is fine-tuned on CIFAR-10 to recover accuracy.

The fine-tuning process saves:

- best fine-tuned checkpoint
- last fine-tuned checkpoint
- training history
- loss curve
- accuracy curve
- MACs and parameter reduction record

## Outputs

The project records the following results:

- test accuracy before pruning
- test accuracy after pruning
- test accuracy after fine-tuning
- training loss and test loss
- training accuracy and test accuracy
- number of parameters before and after pruning
- MACs before and after pruning
- MACs reduction percentage
- parameter reduction percentage

## Common Errors

### `ModuleNotFoundError: No module named 'models'`

This usually means the notebook or script cannot find the `pytorch-cifar` folder.

Make sure the path is correctly added:

```python
sys.path.append(str(CIFAR_ROOT))
```

Also make sure `models/` exists inside the `pytorch-cifar` folder.

### `FileNotFoundError`

This usually means the checkpoint path is wrong.

Check whether the checkpoint file exists and whether `dir_load_path` points to the correct file.

### Model Architecture Mismatch

A checkpoint trained for VGG cannot be loaded into ResNet18, and a ResNet18 checkpoint cannot be loaded into VGG.

Make sure the checkpoint matches the model architecture used in the notebook.

## Recommended GitHub Upload

Recommended files to upload:

```text
README.md
pruning_finetune.ipynb
modified_main.py
```

Optional:

```text
small result files
loss_curve.png
acc_curve.png
recuction_record.txt
```

Not recommended for normal GitHub upload:

```text
large .pth checkpoint files
large checkpoint folders
```

For large checkpoints, use Google Drive or Git LFS.

## Acknowledgement

This project is based on an external `pytorch-cifar` repository. The original repository provides the CIFAR-10 training framework and model definitions.

This project modifies the training loss and adds pruning and fine-tuning experiments for studying model compression.
