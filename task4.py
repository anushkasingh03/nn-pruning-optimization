"""
Task 4: Post-Training Quantization
Experiment 1: Min-max PTQ (8, 4, 2 bits)
"""

import os
import sys
import copy
import csv

import torch
import torch.nn as nn
import numpy as np
import torchvision
import torchvision.transforms as transforms

# Import the model 
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.resnet import ResNet18


#  Device selection
if torch.cuda.is_available():
    device = 'cuda'
elif torch.backends.mps.is_available():
    device = 'mps'
else:
    device = 'cpu'
print(f'==> Using device: {device}')


#  Test data loader
transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2023, 0.1994, 0.2010)),
])

testset = torchvision.datasets.CIFAR10(
    root='./data', train=False, download=True, transform=transform_test)
testloader = torch.utils.data.DataLoader(
    testset, batch_size=100, shuffle=False, num_workers=0)


#  Load the pretrained FP32 baseline

def load_baseline(checkpoint_path: str = './checkpoint/ckpt_93.22.pth') -> nn.Module:
    """Load the FP32 ResNet-18 checkpoint trained by train.py."""
    net = ResNet18().to(device)
    assert os.path.isfile(checkpoint_path), (
        f'Checkpoint not found at {checkpoint_path}.')
    ckpt = torch.load(checkpoint_path, map_location=device)
    state = ckpt['net']
    # Strip 'module.' prefix if present 
    state = {k.replace('module.', ''): v for k, v in state.items()}
    net.load_state_dict(state)
    net.eval()
    print(f'==> Loaded baseline checkpoint '
          f'(stored acc={ckpt["acc"]:.2f}%, epoch={ckpt["epoch"]})')
    return net


#  Evaluation function 
def evaluate(net: nn.Module) -> float:
    """Return top-1 accuracy (%) on the test set."""
    net.eval()
    correct = total = 0
    with torch.no_grad():
        for inputs, targets in testloader:
            inputs, targets = inputs.to(device), targets.to(device)
            _, predicted = net(inputs).max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    return 100.0 * correct / total


#  min-max quantization
def quantize_dequantize_minmax(x: torch.Tensor, num_bits: int) -> torch.Tensor:
    """
    Min-max quantization: quantize tensor x to num_bits, then dequantize
    back to float. Result is a float tensor whose values lie on a discrete grid
    of 2^num_bits levels spanning [x.min(), x.max()].
    """
    qmin = 0
    qmax = 2 ** num_bits - 1

    x_min = x.min().item()
    x_max = x.max().item()

    # Avoid division by zero on degenerate (constant) tensors
    if x_max == x_min:
        return x.clone()

    scale = (x_max - x_min) / (qmax - qmin)
    zero_point = qmin - x_min / scale

    # Quantize: round to nearest integer level, clamp to valid range
    x_q = torch.round(x / scale + zero_point).clamp(qmin, qmax)
    # Dequantize: convert back to float
    x_dq = (x_q - zero_point) * scale
    return x_dq


#  Weight quantization
def quantize_model_weights(net: nn.Module, num_bits: int) -> None:
    """
    Quantize the weight tensor of every Conv2d and Linear layer in place.
    Modifies net.
    """
    with torch.no_grad():
        for module in net.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                module.weight.data = quantize_dequantize_minmax(
                    module.weight.data, num_bits)


# ══════════════════════════════════════════════════════════════════════════════
#  Activation quantization: two-pass approach using forward hooks
#
#  Pass 1 (calibration): run a few batches through the model and record the
#  observed min/max of each layer's output activations.
#
#  Pass 2 (inference): install hooks that quantize each layer's output on the
#  fly using the recorded ranges.
# ══════════════════════════════════════════════════════════════════════════════
class ActivationObserver:
    """Records the running min and max of a layer's output during calibration."""
    def __init__(self):
        self.min_val = float('inf')
        self.max_val = float('-inf')

    def __call__(self, module, inputs, output):
        cur_min = output.min().item()
        cur_max = output.max().item()
        if cur_min < self.min_val:
            self.min_val = cur_min
        if cur_max > self.max_val:
            self.max_val = cur_max


def collect_activation_ranges(net: nn.Module, calib_loader, num_batches: int = 10):
    """
    Run a small number of batches through the model and record the
    min/max of each Conv/Linear/BN layer's output. Returns a dict
    mapping module -> ActivationObserver.
    """
    observers = {}
    handles = []

    # Attach an observer hook to every layer whose output we want to quantize.
    # We hook BN layers (the standard place to quantize activations in a
    # ResNet) and the final Linear layer.
    for module in net.modules():
        if isinstance(module, (nn.BatchNorm2d, nn.Linear)):
            obs = ActivationObserver()
            observers[module] = obs
            handles.append(module.register_forward_hook(obs))

    net.eval()
    with torch.no_grad():
        for i, (inputs, _) in enumerate(calib_loader):
            if i >= num_batches:
                break
            inputs = inputs.to(device)
            net(inputs)

    # Remove the observer hooks once calibration is done
    for h in handles:
        h.remove()

    return observers


def install_activation_quantizers(net: nn.Module, observers: dict, num_bits: int):
    """
    Install forward hooks that quantize each layer's output using the
    pre-computed min/max ranges from calibration. Returns a list of
    hook handles so the caller can remove them later if desired.
    """
    handles = []

    def make_hook(min_val, max_val):
        qmin = 0
        qmax = 2 ** num_bits - 1
        # Pre-compute scale and zero_point
        if max_val == min_val:
            scale = 1.0
            zero_point = 0.0
        else:
            scale = (max_val - min_val) / (qmax - qmin)
            zero_point = qmin - min_val / scale

        def hook(module, inputs, output):
            x_q = torch.round(output / scale + zero_point).clamp(qmin, qmax)
            return (x_q - zero_point) * scale
        return hook

    for module, obs in observers.items():
        h = module.register_forward_hook(
            make_hook(obs.min_val, obs.max_val))
        handles.append(h)

    return handles


#  weights + activations quantization at a given bit-width
def ptq_minmax(baseline_net: nn.Module, calib_loader, num_bits: int) -> float:
    """
    Apply min-max PTQ to a fresh copy of baseline_net at the given bit-width
    (weights + activations) and return the resulting test accuracy.
    """
    net = copy.deepcopy(baseline_net)

    # Step A: quantize weights in place
    quantize_model_weights(net, num_bits)

    # Step B: calibrate activation ranges by observing a few batches
    observers = collect_activation_ranges(net, calib_loader, num_batches=10)

    # Step C: install activation quantization hooks
    install_activation_quantizers(net, observers, num_bits)

    # Step D: evaluate
    return evaluate(net)


#  Calibration loader (small subset of the training set, no augmentation)
def make_calibration_loader(num_images: int = 1000, batch_size: int = 100):
    """Return a DataLoader over a small subset of CIFAR-10 train (no aug)."""
    calib_set = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform_test)
    indices = list(range(num_images))
    subset = torch.utils.data.Subset(calib_set, indices)
    return torch.utils.data.DataLoader(
        subset, batch_size=batch_size, shuffle=False, num_workers=0)


#  Experiment 1 Min-max PTQ
def run_experiment_1():
    os.makedirs('results', exist_ok=True)
    results = []

    # Load baseline and measure FP32 accuracy
    baseline_net = load_baseline()
    fp32_acc = evaluate(baseline_net)
    print(f'\nFP32 baseline accuracy: {fp32_acc:.2f}%\n')
    results.append({
        'experiment': 'FP32 baseline',
        'bits': 32,
        'method': 'none',
        'accuracy': round(fp32_acc, 2),
    })

    # Build calibration loader once and reuse
    calib_loader = make_calibration_loader(num_images=1000)

    # Bit-width sweep
    print('Experiment 1: Min-max')
    for bits in [8, 4, 2]:
        acc = ptq_minmax(baseline_net, calib_loader, num_bits=bits)
        print(f'  Accuracy at {bits} bits: {acc:.2f}%')
        results.append({
            'experiment': 'min-max PTQ',
            'bits': bits,
            'method': 'min-max',
            'accuracy': round(acc, 2),
        })

    # Result CSV
    csv_path = 'results/task4_experiment1.csv'
    fieldnames = ['experiment', 'bits', 'method', 'accuracy']
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f'\n==> Results saved to {csv_path}')

    # Summary table
    print('\n{:<20} {:>6} {:>12} {:>10}'.format(
        'Experiment', 'Bits', 'Method', 'Accuracy'))
    print('-' * 52)
    for r in results:
        print('{:<20} {:>6} {:>12} {:>9.2f}%'.format(
            r['experiment'], r['bits'], r['method'], r['accuracy']))


#  Experiment 2: KL-divergence calibration (TensorRT-style)

from models.resnet import BasicBlock


class PositiveHistogramObserver:
    """Records a histogram of non-negative activation values."""
    def __init__(self, num_bins: int = 2048):
        self.num_bins = num_bins
        self.histogram = np.zeros(num_bins, dtype=np.float64)
        self.max_val = 0.0

    def observe(self, x: torch.Tensor):
        batch_max = x.max().item()
        if batch_max <= 0:
            return  # all zeros, nothing to observe

        if self.max_val == 0.0:
            self.max_val = batch_max

        if batch_max > self.max_val:
            # Rebin the existing histogram into a wider range
            new_max = batch_max * 1.1
            old_edges = np.linspace(0, self.max_val, self.num_bins + 1)
            new_edges = np.linspace(0, new_max, self.num_bins + 1)
            old_centers = (old_edges[:-1] + old_edges[1:]) / 2
            new_idx = np.clip(
                np.searchsorted(new_edges, old_centers) - 1,
                0, self.num_bins - 1)
            new_hist = np.zeros(self.num_bins, dtype=np.float64)
            np.add.at(new_hist, new_idx, self.histogram)
            self.histogram = new_hist
            self.max_val = new_max

        flat = x.flatten().cpu().numpy()
        batch_hist, _ = np.histogram(
            flat, bins=self.num_bins, range=(0, self.max_val))
        self.histogram += batch_hist


class SignedMinMaxObserver:
    """Signed min-max observer for the final Linear layer."""
    def __init__(self):
        self.min_val = float('inf')
        self.max_val = float('-inf')

    def observe(self, x: torch.Tensor):
        cur_min = x.min().item()
        cur_max = x.max().item()
        if cur_min < self.min_val:
            self.min_val = cur_min
        if cur_max > self.max_val:
            self.max_val = cur_max


def collect_kl_calibration(net: nn.Module, calib_loader,
                           num_batches: int = 10, num_bins: int = 2048):
    """
    Attach calibration hooks at safe post-ReLU points:
      - BasicBlock outputs (always post-ReLU by construction)
      - The top-level bn1 (manually apply ReLU inside the hook)
      - The final Linear layer (signed min-max, no ReLU after)
    """
    observers = {}
    handles = []

    def make_positive_hook(obs, apply_relu: bool):
        def hook(module, inputs, output):
            x = output.detach()
            if apply_relu:
                x = torch.relu(x)
            obs.observe(x)
        return hook

    def make_signed_hook(obs):
        def hook(module, inputs, output):
            obs.observe(output.detach())
        return hook

    # The top-level bn1 — followed by F.relu in the forward pass
    top_bn1 = net.bn1
    obs_bn1 = PositiveHistogramObserver(num_bins=num_bins)
    observers[top_bn1] = obs_bn1
    handles.append(top_bn1.register_forward_hook(
        make_positive_hook(obs_bn1, apply_relu=True)))

    # Every BasicBlock — its forward ends with F.relu, so output is non-negative
    for module in net.modules():
        if isinstance(module, BasicBlock):
            obs = PositiveHistogramObserver(num_bins=num_bins)
            observers[module] = obs
            handles.append(module.register_forward_hook(
                make_positive_hook(obs, apply_relu=False)))

    # Final Linear layer — signed logits
    obs_lin = SignedMinMaxObserver()
    observers[net.linear] = obs_lin
    handles.append(net.linear.register_forward_hook(make_signed_hook(obs_lin)))

    net.eval()
    with torch.no_grad():
        for i, (inputs, _) in enumerate(calib_loader):
            if i >= num_batches:
                break
            inputs = inputs.to(device)
            net(inputs)

    for h in handles:
        h.remove()

    return observers


def compute_kl_threshold(histogram: np.ndarray, num_bits: int) -> int:
    """
    TensorRT-style KL-divergence calibration on a non-negative histogram.
    Returns the bin index of the threshold minimizing D_KL(P || Q).
    """
    num_bins = len(histogram)
    num_quant_levels = 2 ** num_bits

    if num_bins <= num_quant_levels:
        return num_bins

    best_threshold_bin = num_bins  # default: use the full range (no clipping)
    best_kl = float('inf')

    for threshold_bin in range(num_quant_levels, num_bins + 1):
        # Reference distribution P: clip tail mass into the last bin
        P = histogram[:threshold_bin].astype(np.float64).copy()
        P[-1] += histogram[threshold_bin:].sum()

        P_sum = P.sum()
        if P_sum == 0:
            continue
        P_norm = P / P_sum

        # Quantized distribution Q: merge source bins into num_quant_levels groups,
        # then expand back, distributing mass over originally non-zero source bins.
        Q = np.zeros(threshold_bin, dtype=np.float64)
        bins_per_level = threshold_bin / num_quant_levels

        for q in range(num_quant_levels):
            start = int(np.floor(q * bins_per_level))
            end = int(np.floor((q + 1) * bins_per_level))
            if q == num_quant_levels - 1:
                end = threshold_bin
            end = max(end, start + 1)
            end = min(end, threshold_bin)

            source_slice = histogram[start:end]
            mass = source_slice.sum()
            if mass == 0:
                continue
            nonzero_count = (source_slice > 0).sum()
            if nonzero_count == 0:
                continue
            share = mass / nonzero_count
            for i in range(start, end):
                if histogram[i] > 0:
                    Q[i] = share

        Q_sum = Q.sum()
        if Q_sum == 0:
            continue
        Q_norm = Q / Q_sum

        mask = (P_norm > 0) & (Q_norm > 0)
        if not mask.any():
            continue
        kl = float(np.sum(P_norm[mask] * np.log(P_norm[mask] / Q_norm[mask])))

        if kl < best_kl:
            best_kl = kl
            best_threshold_bin = threshold_bin

    return best_threshold_bin


def install_kl_activation_quantizers(net: nn.Module, observers: dict,
                                      num_bits: int):
    """
    Install inference-time quantization hooks using KL-chosen thresholds
    for positive (post-ReLU) observers and min-max for signed observers.
    """
    handles = []

    def make_positive_hook(threshold, num_bits, apply_relu: bool):
        # Unsigned quantization of non-negative values into [0, threshold].
        qmin = 0
        qmax = 2 ** num_bits - 1
        scale = threshold / qmax if threshold > 0 else 1.0

        def hook(module, inputs, output):
            x = output
            if apply_relu:
                x = torch.relu(x)
            x_q = torch.round(x / scale).clamp(qmin, qmax)
            return x_q * scale
        return hook

    def make_signed_hook(min_val, max_val, num_bits):
        qmin = 0
        qmax = 2 ** num_bits - 1
        if max_val == min_val:
            def hook(module, inputs, output):
                return output
            return hook
        scale = (max_val - min_val) / (qmax - qmin)
        zero_point = qmin - min_val / scale

        def hook(module, inputs, output):
            x_q = torch.round(output / scale + zero_point).clamp(qmin, qmax)
            return (x_q - zero_point) * scale
        return hook

    # Re-identify which modules need which hook kind based on observer type.
    top_bn1 = net.bn1
    for module, obs in observers.items():
        if isinstance(obs, PositiveHistogramObserver):
            best_bin = compute_kl_threshold(obs.histogram, num_bits)
            threshold = (best_bin / obs.num_bins) * obs.max_val
            if threshold <= 0:
                threshold = obs.max_val if obs.max_val > 0 else 1.0
            apply_relu = (module is top_bn1)  # only the top bn1 needs ReLU
            h = module.register_forward_hook(
                make_positive_hook(threshold, num_bits, apply_relu))
        else:  # SignedMinMaxObserver
            h = module.register_forward_hook(
                make_signed_hook(obs.min_val, obs.max_val, num_bits))
        handles.append(h)

    return handles


def ptq_kl(baseline_net: nn.Module, calib_loader, num_bits: int) -> float:
    """
    PTQ with KL-divergence calibration for post-ReLU activations.
    Weights are quantized with per-tensor min-max.
    """
    net = copy.deepcopy(baseline_net)
    quantize_model_weights(net, num_bits)
    observers = collect_kl_calibration(
        net, calib_loader, num_batches=10, num_bins=2048)
    install_kl_activation_quantizers(net, observers, num_bits)
    return evaluate(net)


#  Experiment 2 runner (8-bit only, per task specification)

def run_experiment_2():
    os.makedirs('results', exist_ok=True)
    results = []

    baseline_net = load_baseline()
    fp32_acc = evaluate(baseline_net)
    print(f'\nFP32 baseline accuracy: {fp32_acc:.2f}%\n')
    results.append({
        'experiment': 'FP32 baseline', 'bits': 32,
        'calibration': 'none', 'accuracy': round(fp32_acc, 2),
    })

    calib_loader = make_calibration_loader(num_images=1000)

    print('Experiment 2: min-max vs KL-divergence calibration (8 bits)')

    print('\n  Running min-max PTQ at 8 bits')
    acc_minmax = ptq_minmax(baseline_net, calib_loader, num_bits=8)
    print(f'  Min-max accuracy:       {acc_minmax:.2f}%')
    results.append({
        'experiment': 'min-max PTQ', 'bits': 8,
        'calibration': 'min-max', 'accuracy': round(acc_minmax, 2),
    })

    print('\n  Running KL-divergence PTQ at 8 bits')
    acc_kl = ptq_kl(baseline_net, calib_loader, num_bits=8)
    print(f'  KL-divergence accuracy: {acc_kl:.2f}%')
    results.append({
        'experiment': 'KL PTQ', 'bits': 8,
        'calibration': 'KL', 'accuracy': round(acc_kl, 2),
    })

    csv_path = 'results/task4_experiment2.csv'
    fieldnames = ['experiment', 'bits', 'calibration', 'accuracy']
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f'\n==> Results saved to {csv_path}')

    print('\n{:<20} {:>6} {:>14} {:>10}'.format(
        'Experiment', 'Bits', 'Calibration', 'Accuracy'))
    print('-' * 54)
    for r in results:
        print('{:<20} {:>6} {:>14} {:>9.2f}%'.format(
            r['experiment'], r['bits'], r['calibration'], r['accuracy']))
        

#  Experiment 3: Per-channel weight quantization

def quantize_dequantize_minmax_per_channel(weight: torch.Tensor,
                                            num_bits: int) -> torch.Tensor:
    
    # Symmetric signed range: e.g. for 4 bits, [-7, 7]
    qmax = 2 ** (num_bits - 1) - 1

    out_ch = weight.shape[0]
    w_flat = weight.reshape(out_ch, -1)

    # Per-channel max of |w|
    w_absmax = w_flat.abs().max(dim=1, keepdim=True).values   # shape [out_ch, 1]

    # Avoid division by zero on constant-zero filters
    w_absmax = torch.where(w_absmax == 0,
                           torch.ones_like(w_absmax),
                           w_absmax)

    scale = w_absmax / qmax                                    # shape [out_ch, 1]

    # Symmetric quantize: round, clamp to [-qmax, qmax], dequantize
    w_q = torch.round(w_flat / scale).clamp(-qmax, qmax)
    w_dq = w_q * scale

    return w_dq.reshape(weight.shape)

def quantize_model_weights_per_channel(net: nn.Module, num_bits: int) -> None:
    """
    Quantize every Conv2d and Linear weight tensor per-output-channel.
    Each filter gets its own scale.
    """
    with torch.no_grad():
        for module in net.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                module.weight.data = quantize_dequantize_minmax_per_channel(
                    module.weight.data, num_bits)


def ptq_minmax_per_channel(baseline_net: nn.Module, calib_loader,
                           num_bits: int) -> float:
    """
    PTQ using per-channel weight quantization and per-tensor min-max
    activation quantization (same activation scheme as Experiment 1).
    """
    net = copy.deepcopy(baseline_net)
    quantize_model_weights_per_channel(net, num_bits)
    observers = collect_activation_ranges(net, calib_loader, num_batches=10)
    install_activation_quantizers(net, observers, num_bits)
    return evaluate(net)


#  Experiment 3 runner

def run_experiment_3():
    os.makedirs('results', exist_ok=True)
    results = []

    baseline_net = load_baseline()
    fp32_acc = evaluate(baseline_net)
    print(f'\nFP32 baseline accuracy: {fp32_acc:.2f}%\n')
    results.append({
        'experiment': 'FP32 baseline', 'bits': 32,
        'weight_quant': 'none', 'accuracy': round(fp32_acc, 2),
    })

    print('Experiment 3: per-layer vs per-channel weight quantization (4 bits)')

    # Per-layer weight quantization at 4 bits, FP32 activations
    print('\n  Running per-layer weight quantization at 4 bits')
    net_pl = copy.deepcopy(baseline_net)
    quantize_model_weights(net_pl, num_bits=4)
    acc_pl = evaluate(net_pl)
    print(f'  Per-layer accuracy:   {acc_pl:.2f}%')
    results.append({
        'experiment': 'per-layer (W only)', 'bits': 4,
        'weight_quant': 'per-layer', 'accuracy': round(acc_pl, 2),
    })

    # Per-channel weight quantization at 4 bits, FP32 activations
    print('\n  Running per-channel weight quantization at 4 bits')
    net_pc = copy.deepcopy(baseline_net)
    quantize_model_weights_per_channel(net_pc, num_bits=4)
    acc_pc = evaluate(net_pc)
    print(f'  Per-channel accuracy: {acc_pc:.2f}%')
    results.append({
        'experiment': 'per-channel (W only)', 'bits': 4,
        'weight_quant': 'per-channel', 'accuracy': round(acc_pc, 2),
    })

    csv_path = 'results/task4_experiment3.csv'
    fieldnames = ['experiment', 'bits', 'weight_quant', 'accuracy']
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f'\n==> Results saved to {csv_path}')

    print('\n{:<24} {:>6} {:>14} {:>10}'.format(
        'Experiment', 'Bits', 'Weight Quant', 'Accuracy'))
    print('-' * 58)
    for r in results:
        print('{:<24} {:>6} {:>14} {:>9.2f}%'.format(
            r['experiment'], r['bits'], r['weight_quant'], r['accuracy']))
    
if __name__ == '__main__':
    run_experiment_1()
    run_experiment_2()
    run_experiment_3()