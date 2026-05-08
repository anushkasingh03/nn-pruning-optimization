# Pruning and Quantization for Deep Neural Network Acceleration

This repository contains the implementation and experimental results for our course project on neural network compression using pruning and quantization techniques. The project studies both structured and unstructured compression methods on ResNet-18 trained on CIFAR-10.

The repository includes implementations for:

- Magnitude-based pruning
- Group LASSO pruning
- Dynamic channel pruning
- Post-training quantization (PTQ)
- Quantization-aware training (QAT)
- Binary and ternary neural networks
- Joint pruning and quantization

---

# Environment Setup

Experiments were implemented in Python using PyTorch.

## Requirements

- Python 3.10+
- PyTorch 2.x
- torchvision
- numpy
- matplotlib
- thop
- torch-pruning

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# Baseline Training

All experiments use a shared FP32 ResNet-18 baseline trained on CIFAR-10.

To train the baseline model:

```bash
python train_baseline.py
```

Baseline statistics:

- Dataset: CIFAR-10
- Model: ResNet-18
- Accuracy: 93.22%
- Parameters: 11.17M
- FLOPs: 558M

Checkpoint location:

```text
./checkpoint/ckpt_93.22.pth
```

---

# Running Experiments

## Task 1 — Magnitude Pruning and Network Slimming

Element-wise pruning:

```bash
python task1_pruning/run_pruning.py --mode element --sparsity 0.7
```

Filter-wise pruning:

```bash
python task1_pruning/run_pruning.py --mode filter --sparsity 0.5
```

Network slimming:

```bash
python task1_pruning/network_slimming.py --lambda 1e-4
```

### Task 1 Details

Task 1 evaluates:

- Element-wise magnitude pruning
- Filter-wise structured pruning
- Network slimming via BN regularization

Experiments sweep pruning ratios:

```text
0.3, 0.5, 0.7, 0.9
```

All pruned models are fine-tuned for 10 epochs after pruning.

---

## Task 2 — Group LASSO Structured Pruning

```bash
python task2_group_lasso/train_group_lasso.py --lambda 1e-4 --threshold 0.1
```

### Task 2 Details

Task 2 implements Group LASSO structured pruning using filter-level group regularization.

Experiments sweep:

```text
λ ∈ {1e-4, 1e-3, 1e-2}
τ ∈ {0.01, 0.25, 0.9}
```

Filters with low group norms are physically removed using Torch-Pruning before fine-tuning.

---

## Task 3 — Dynamic Pruning

Winner-Takes-All (WTA):

```bash
python task3_dynamic_pruning/train_fbs.py --mode wta --density 0.5
```

Threshold gating:

```bash
python task3_dynamic_pruning/train_fbs.py --mode threshold --lambda 5e-4
```

### Task 3 Details

Task 3 implements dynamic channel pruning using lightweight gating networks.

Two gating strategies are evaluated:

- Winner-Takes-All (WTA)
- Threshold-based gating

The implementation includes:

- Straight-through estimators (STE)
- FLOP accounting with channel propagation
- Residual-aware mask handling

---

## Task 4 — Post-Training Quantization (PTQ)

Run all PTQ experiments:

```bash
python task_4.py
```

### Task 4 Details

Task 4 implements several post-training quantization experiments on ResNet-18 using simulated quantization.

The implementation supports:

- Min-max PTQ
- KL-divergence calibration
- Per-layer vs per-channel quantization
- Bias quantization ablation

The script automatically detects and uses:

- CUDA GPU
- Apple MPS
- CPU fallback

Calibration uses 1,000 CIFAR-10 training images without augmentation.

---

### Experiment 1 — Bit-Width Sweep

Evaluates min-max PTQ at:

- 8-bit
- 4-bit
- 2-bit

Weights and activations are quantized using asymmetric min-max fake quantization.

Results:

```text
results/task_4_experiment1.csv
```

---

### Experiment 2 — KL-Divergence Calibration

Compares:

- Min-max calibration
- KL-divergence calibration

Uses:

- 2048-bin activation histograms
- KL-divergence threshold search

Results:

```text
results/task_4_experiment2.csv
```

---

### Experiment 3 — Per-Layer vs Per-Channel Quantization

Compares:

- Per-tensor symmetric quantization
- Per-channel symmetric quantization

Only weights are quantized in this experiment to isolate quantization granularity effects.

Results:

```text
results/task_4_experiment3.csv
```

---

### Experiment 4 — Bias Quantization Ablation

Compares:

- Quantized biases
- FP32 biases

Results:

```text
results/task_4_experiment4.csv
```


## Task 5 — Quantization-Aware Training (QAT)
### Neural Network Pruning and Quantization

This repository contains experiments for a pruning and quantization study on
ResNet-18 and MobileNetV2 using CIFAR-10. The current branch focuses on
Task 5: quantization-aware training (QAT), with Task 4 post-training
quantization (PTQ) results used as comparison baselines.

### Task 5 Overview

Task 5 evaluates whether QAT improves accuracy after low-bit quantization.
The main experiment starts from the shared FP32 ResNet-18 CIFAR-10 checkpoint
and fine-tunes the model with fake quantization enabled.

The key idea is:

```text
FP32 checkpoint -> fake quantization during training -> low-bit evaluation
```

Unlike PTQ, which quantizes only after training, QAT exposes the model to
rounding and clipping noise during fine-tuning. Gradients are passed through
the fake quantizer using a straight-through estimator (STE).

### Repository Layout

```text
.
├── models/
│   ├── resnet.py                  # Quantization-friendly ResNet-18
│   └── old_resnet.py              # Original ResNet implementation
├── checkpoints/
│   ├── ckpt_93.22.pth             # Shared FP32 ResNet-18 checkpoint
│   ├── mobilenetv2_cifar10_fp32.pth
│   ├── mobilenetv2_cifar10_ptq_8bit.pth
│   └── mobilenetv2_cifar10_qat_8bit.pth
├── results/
│   ├── task5_mobilenet_extension_summary.json
│   ├── mobilenet_ptq_8bit_result.json
│   ├── mobilenet_qat_8bit_result.json
│   └── *_history.json
├── task5_subtask_1_and_2.ipynb    # Main simulated STE-QAT experiment
├── task5_qat.ipynb                # PyTorch eager-mode converted QAT experiment
├── MobileNet_Extension_Notebook.ipynb
└── bn_folding.ipynb               # BN folding and INT8 PTQ support experiment
```

### Main ResNet-18 QAT Results

The main reported QAT numbers come from `task5_subtask_1_and_2.ipynb`.
They should be interpreted as simulated/fake-quantized QAT results, not as
hardware deployment benchmarks.

FP32 baseline accuracy: `93.22%`

| Precision | Task 4 PTQ Acc. | Task 5 QAT Acc. | QAT Gain |
|---:|---:|---:|---:|
| 8-bit | 93.27% | 94.41% | +1.14 pp |
| 4-bit | 33.09% | 93.10% | +60.01 pp |
| 2-bit | 10.00% | 23.28% | +13.28 pp |

The result matches the expected behavior of QAT: PTQ works well at 8-bit,
but collapses at lower precision, while QAT recovers much of the accuracy by
training the model under quantization noise.

### Converted QAT Sanity Check

`task5_qat.ipynb` uses PyTorch eager-mode QAT and converts the model to
quantized modules before evaluation. These results are more conservative:

| Precision | Converted QAT Acc. |
|---:|---:|
| 8-bit | 93.87% |
| 4-bit | 70.48% |
| 2-bit | 10.00% |

This distinction matters. Simulated QAT measures robustness to quantization
noise, while converted QAT is closer to deployment behavior.

### MobileNetV2 Extension

The MobileNetV2 extension tests whether QAT helps a compact architecture,
which is usually more sensitive to quantization.

| Model | FP32 Acc. | PTQ 8-bit Acc. | QAT 8-bit Acc. | QAT Gain |
|---|---:|---:|---:|---:|
| MobileNetV2 | 85.50% | 82.65% | 84.03% | +1.38 pp |

The MobileNetV2 result is an extension, not the main Task 5 baseline.

### Important Interpretation Notes

- The main ResNet-18 table uses simulated QAT with fake quantization and STE.
- The simulated QAT result should not be claimed as deployable INT4/INT2
  hardware inference.
- Task 4 PTQ results are used only as comparison baselines.
- The shared ResNet-18 checkpoint is `checkpoints/ckpt_93.22.pth`.
- The stale MobileNet JSON result files have been aligned with the notebook
  summary results.

### Reproduction Notes

Most experiments were run in Google Colab with GPU support. The notebooks
expect the project to be mounted at:

```text
/content/drive/MyDrive/ML_Learning_Theory
```

For local use, update the notebook path variables before running.

Required Python packages include:

```text
torch
torchvision
numpy
pandas
```

The core experiment order is:

1. Load the FP32 ResNet-18 checkpoint.
2. Run Task 4 PTQ or use the saved Task 4 PTQ baseline numbers.
3. Run `task5_subtask_1_and_2.ipynb` for simulated QAT.
4. Optionally run `task5_qat.ipynb` for converted QAT.
5. Optionally run `MobileNet_Extension_Notebook.ipynb` for the compact-model
   extension.

## Task 6 — Binary and Ternary Networks

BinaryConnect:

```bash
python task6_binary_networks/train_binaryconnect.py
```

Ternary Weight Networks:

```bash
python task6_binary_networks/train_twn.py
```

XNOR-Net:

```bash
python task6_binary_networks/train_xnor.py
```

### Task 6 Details

Task 6 evaluates:

- BinaryConnect (BC)
- Ternary Weight Networks (TWN)
- XNOR-Net

BinaryConnect binarizes weights during the forward pass while retaining FP32 latent weights for optimization.

TWN extends this approach using ternary weights:

```text
{-1, 0, +1}
```

XNOR-Net additionally binarizes activations using STE-based binary activation modules.

The first convolution layer and residual shortcut connections remain in FP32 for stability.

---

## Task 7 — Joint Pruning and Quantization

```bash
python task7_joint_compression/run_joint.py --prune_ratio 0.85 --bits 5
```

### Task 7 Details

Task 7 evaluates combined pruning and quantization pipelines.

The implementation performs:

1. Pruning
2. Fine-tuning
3. Quantization

Experiments sweep:

- 15 pruning ratios
- Bit-widths `{2,3,4,5,6,8}`

A total of 49 compression configurations are evaluated.

Additional matched-size baselines compare:

- Pruning-only compression
- Quantization-only compression
- Joint compression

---

# Experimental Details

All experiments use:

- CIFAR-10 dataset
- ResNet-18 backbone
- SGD with momentum 0.9
- Weight decay `5×10^-4`
- Cosine annealing learning rate schedule
- Random crop and horizontal flip augmentation

Unless otherwise stated:

- pruning experiments fine-tune for 10 epochs,
- QAT experiments fine-tune for 20 epochs,
- binary/ternary models fine-tune for 15 epochs.

---

# Reproducibility

All experiments use:

- Fixed CIFAR-10 preprocessing
- Shared FP32 checkpoint
- Deterministic evaluation setup
- Identical calibration subsets

The repository includes:

- CSV result files
- Plotting utilities
- Calibration code
- Quantization implementations
- Evaluation scripts
- Training checkpoints

---

# Notes

The PTQ and QAT experiments use simulated quantization with floating-point dequantization rather than deployment-specific integer inference backends.

Therefore, reported metrics should be interpreted as algorithmic accuracy comparisons rather than hardware latency measurements.
