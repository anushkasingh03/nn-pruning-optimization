# Neural Network Pruning and Quantization

This repository contains experiments for a pruning and quantization study on
ResNet-18 and MobileNetV2 using CIFAR-10. The current branch focuses on
Task 5: quantization-aware training (QAT), with Task 4 post-training
quantization (PTQ) results used as comparison baselines.

## Task 5 Overview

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

## Repository Layout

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

## Main ResNet-18 QAT Results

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

## Converted QAT Sanity Check

`task5_qat.ipynb` uses PyTorch eager-mode QAT and converts the model to
quantized modules before evaluation. These results are more conservative:

| Precision | Converted QAT Acc. |
|---:|---:|
| 8-bit | 93.87% |
| 4-bit | 70.48% |
| 2-bit | 10.00% |

This distinction matters. Simulated QAT measures robustness to quantization
noise, while converted QAT is closer to deployment behavior.

## MobileNetV2 Extension

The MobileNetV2 extension tests whether QAT helps a compact architecture,
which is usually more sensitive to quantization.

| Model | FP32 Acc. | PTQ 8-bit Acc. | QAT 8-bit Acc. | QAT Gain |
|---|---:|---:|---:|---:|
| MobileNetV2 | 85.50% | 82.65% | 84.03% | +1.38 pp |

The MobileNetV2 result is an extension, not the main Task 5 baseline.

## Important Interpretation Notes

- The main ResNet-18 table uses simulated QAT with fake quantization and STE.
- The simulated QAT result should not be claimed as deployable INT4/INT2
  hardware inference.
- Task 4 PTQ results are used only as comparison baselines.
- The shared ResNet-18 checkpoint is `checkpoints/ckpt_93.22.pth`.
- The stale MobileNet JSON result files have been aligned with the notebook
  summary results.

## Reproduction Notes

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
