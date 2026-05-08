import os
import sys
import copy
import csv

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms

# Import the model 
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.resnet import ResNet18, BasicBlock

#  Device selection
if torch.cuda.is_available():
    device = 'cuda'
elif torch.backends.mps.is_available():
    device = 'mps'
else:
    device = 'cpu'
print(f'==> Using device: {device}')


#  Data loaders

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


#  Calibration loader 

def make_calibration_loader(num_images: int = 1000, batch_size: int = 100):
    """Return a DataLoader over a small subset of CIFAR-10 train (no aug)."""
    calib_set = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform_test)
    indices = list(range(num_images))
    subset = torch.utils.data.Subset(calib_set, indices)
    return torch.utils.data.DataLoader(
        subset, batch_size=batch_size, shuffle=False, num_workers=0)

def quantize_dequantize_minmax(x: torch.Tensor, num_bits: int) -> torch.Tensor:
    """
    Asymmetric min-max fake quantization. Maps [x.min(), x.max()] linearly
    onto the unsigned integer range [0, 2^num_bits - 1].
    """
    qmin = 0
    qmax = 2 ** num_bits - 1

    x_min = x.min().item()
    x_max = x.max().item()

    if x_max == x_min:
        return x.clone()

    scale = (x_max - x_min) / (qmax - qmin)
    zero_point = qmin - x_min / scale

    x_q = torch.round(x / scale + zero_point).clamp(qmin, qmax)
    x_dq = (x_q - zero_point) * scale
    return x_dq


# Weight quantization helpers
def quantize_model_weights(net: nn.Module, num_bits: int) -> None:
    """Per-tensor asymmetric min-max weight quantization (Conv2d + Linear)."""
    with torch.no_grad():
        for module in net.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                module.weight.data = quantize_dequantize_minmax(
                    module.weight.data, num_bits)


# Activation observers 
class PositiveMaxObserver:
    """Records only the running max of non-negative activations (for min-max)."""
    def __init__(self):
        self.max_val = 0.0

    def observe(self, x: torch.Tensor):
        cur_max = x.max().item()
        if cur_max > self.max_val:
            self.max_val = cur_max


class PositiveHistogramObserver:
    """Records a histogram of non-negative activation values (for KL)."""
    def __init__(self, num_bins: int = 2048):
        self.num_bins = num_bins
        self.histogram = np.zeros(num_bins, dtype=np.float64)
        self.max_val = 0.0

    def observe(self, x: torch.Tensor):
        batch_max = x.max().item()
        if batch_max <= 0:
            return

        if self.max_val == 0.0:
            self.max_val = batch_max

        if batch_max > self.max_val:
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
    """Signed min-max observer for the final Linear layer (logits)."""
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


# Unified calibration (parameterized by observer factory) 
def collect_calibration(net: nn.Module, calib_loader,
                        observer_factory_positive,
                        num_batches: int = 10):
    """
    Run calibration at safe post-ReLU hook locations:
      - top-level bn1 (apply ReLU inside hook — safe because F.relu follows)
      - every BasicBlock output (post-ReLU by construction)
      - final Linear layer (signed min-max for logits)

    `observer_factory_positive` is a zero-arg callable returning a fresh
    positive observer (PositiveMaxObserver or PositiveHistogramObserver).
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

    top_bn1 = net.bn1
    obs_bn1 = observer_factory_positive()
    observers[top_bn1] = obs_bn1
    handles.append(top_bn1.register_forward_hook(
        make_positive_hook(obs_bn1, apply_relu=True)))

    for module in net.modules():
        if isinstance(module, BasicBlock):
            obs = observer_factory_positive()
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


# KL threshold search 
def compute_kl_threshold(histogram: np.ndarray, num_bits: int) -> int:
    """
    Sweep candidate clipping thresholds and return the bin index that
    minimizes D_KL(P || Q) between the original and quantized distributions.
    """
    num_bins = len(histogram)
    num_quant_levels = 2 ** num_bits

    if num_bins <= num_quant_levels:
        return num_bins

    best_threshold_bin = num_bins  # default: full range (no clipping)
    best_kl = float('inf')
    min_threshold = max(num_quant_levels, num_bins // 2)
    for threshold_bin in range(min_threshold, num_bins + 1):
        P = histogram[:threshold_bin].astype(np.float64).copy()
        P[-1] += histogram[threshold_bin:].sum()

        P_sum = P.sum()
        if P_sum == 0:
            continue
        P_norm = P / P_sum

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


# Unified quantizer installation 
def install_activation_quantizers(net: nn.Module, observers: dict,
                                  num_bits: int, threshold_fn) -> list:
    """
    Install inference-time activation quantization hooks at the same safe
    locations used during calibration. `threshold_fn(obs) -> float` extracts
    the clipping threshold from each positive observer.
    """
    handles = []
    top_bn1 = net.bn1

    def make_positive_hook(threshold, num_bits, apply_relu: bool):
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

    for module, obs in observers.items():
        if isinstance(obs, SignedMinMaxObserver):
            h = module.register_forward_hook(
                make_signed_hook(obs.min_val, obs.max_val, num_bits))
        else:
            threshold = threshold_fn(obs)
            if threshold <= 0:
                threshold = 1.0
            apply_relu = (module is top_bn1)
            h = module.register_forward_hook(
                make_positive_hook(threshold, num_bits, apply_relu))
        handles.append(h)

    return handles


#  min-max PTQ
def ptq_minmax(baseline_net: nn.Module, calib_loader, num_bits: int,
               weight_quant_fn=None) -> float:
    """
    Min-max PTQ with safe block-level activation hooks.
    Optionally accepts a custom weight_quant_fn(net, num_bits) for Experiment 4.
    """
    net = copy.deepcopy(baseline_net)
    if weight_quant_fn is not None:
        weight_quant_fn(net, num_bits)
    else:
        quantize_model_weights(net, num_bits)
    observers = collect_calibration(
        net, calib_loader,
        observer_factory_positive=PositiveMaxObserver,
        num_batches=10)
    install_activation_quantizers(
        net, observers, num_bits,
        threshold_fn=lambda obs: obs.max_val)
    return evaluate(net)


#  KL PTQ 
def ptq_kl(baseline_net: nn.Module, calib_loader, num_bits: int) -> float:
    """KL-divergence PTQ with safe block-level activation hooks."""
    net = copy.deepcopy(baseline_net)
    quantize_model_weights(net, num_bits)
    observers = collect_calibration(
        net, calib_loader,
        observer_factory_positive=lambda: PositiveHistogramObserver(num_bins=2048),
        num_batches=10)

    def kl_threshold_fn(obs):
        best_bin = compute_kl_threshold(obs.histogram, num_bits)
        return (best_bin / obs.num_bins) * obs.max_val

    install_activation_quantizers(
        net, observers, num_bits,
        threshold_fn=kl_threshold_fn)
    return evaluate(net)


#  EXPERIMENT 1: Min-max PTQ bit-width sweep (8, 4, 2 bits)
def run_experiment_1():
    os.makedirs('results', exist_ok=True)
    results = []

    baseline_net = load_baseline()
    fp32_acc = evaluate(baseline_net)
    print(f'\nFP32 baseline accuracy: {fp32_acc:.2f}%\n')
    results.append({
        'experiment': 'FP32 baseline', 'bits': 32,
        'method': 'none', 'accuracy': round(fp32_acc, 2),
    })

    calib_loader = make_calibration_loader(num_images=1000)

    print('Experiment 1: Min-max PTQ bit-width sweep')
    for bits in [8, 4, 2]:
        print(f'\n  Quantizing weights + activations to {bits} bits...')
        acc = ptq_minmax(baseline_net, calib_loader, num_bits=bits)
        print(f'  Accuracy at {bits} bits: {acc:.2f}%')
        results.append({
            'experiment': 'min-max PTQ', 'bits': bits,
            'method': 'min-max', 'accuracy': round(acc, 2),
        })

    csv_path = 'results/task_4_experiment1.csv'
    fieldnames = ['experiment', 'bits', 'method', 'accuracy']
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f'\n==> Results saved to {csv_path}')

    print('\n{:<20} {:>6} {:>12} {:>10}'.format(
        'Experiment', 'Bits', 'Method', 'Accuracy'))
    print('-' * 52)
    for r in results:
        print('{:<20} {:>6} {:>12} {:>9.2f}%'.format(
            r['experiment'], r['bits'], r['method'], r['accuracy']))


#  EXPERIMENT 2: KL-divergence calibration vs min-max (8 bits)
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

    print('Experiment 2: min-max vs KL-divergence calibration')
    for bits in [8, 4]:
        print(f'\n--- {bits}-bit comparison ---')

        print(f'  Running min-max PTQ at {bits} bits...')
        acc_minmax = ptq_minmax(baseline_net, calib_loader, num_bits=bits)
        print(f'  Min-max accuracy:       {acc_minmax:.2f}%')
        results.append({
            'experiment': 'min-max PTQ', 'bits': bits,
            'calibration': 'min-max', 'accuracy': round(acc_minmax, 2),
        })

        print(f'  Running KL-divergence PTQ at {bits} bits...')
        acc_kl = ptq_kl(baseline_net, calib_loader, num_bits=bits)
        print(f'  KL-divergence accuracy: {acc_kl:.2f}%')
        results.append({
            'experiment': 'KL PTQ', 'bits': bits,
            'calibration': 'KL', 'accuracy': round(acc_kl, 2),
        })

    csv_path = 'results/task_4_experiment2.csv'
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


#  EXPERIMENT 3: Per-layer vs per-channel weight quantization (4 bits)

def quantize_weight_symmetric_per_tensor(weight: torch.Tensor,
                                          num_bits: int) -> torch.Tensor:
    """Per-tensor symmetric: one scale for the whole weight tensor."""
    qmax = 2 ** (num_bits - 1) - 1
    absmax = weight.abs().max().item()
    if absmax == 0:
        return weight.clone()
    scale = absmax / qmax
    w_q = torch.round(weight / scale).clamp(-qmax, qmax)
    return w_q * scale


def quantize_weight_symmetric_per_channel(weight: torch.Tensor,
                                           num_bits: int) -> torch.Tensor:
    """Per-output-channel symmetric: one scale per output filter."""
    qmax = 2 ** (num_bits - 1) - 1
    out_ch = weight.shape[0]
    w_flat = weight.reshape(out_ch, -1)
    w_absmax = w_flat.abs().max(dim=1, keepdim=True).values
    w_absmax = torch.where(w_absmax == 0,
                           torch.ones_like(w_absmax),
                           w_absmax)
    scale = w_absmax / qmax
    w_q = torch.round(w_flat / scale).clamp(-qmax, qmax)
    w_dq = w_q * scale
    return w_dq.reshape(weight.shape)


def quantize_model_weights_with(net: nn.Module, num_bits: int, fn) -> None:
    """Apply quantization function `fn` to every Conv2d/Linear weight."""
    with torch.no_grad():
        for module in net.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                module.weight.data = fn(module.weight.data, num_bits)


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

    print('\n  Running per-layer symmetric weight quantization at 4 bits...')
    net_pl = copy.deepcopy(baseline_net)
    quantize_model_weights_with(
        net_pl, num_bits=4, fn=quantize_weight_symmetric_per_tensor)
    acc_pl = evaluate(net_pl)
    print(f'  Per-layer accuracy:   {acc_pl:.2f}%')
    results.append({
        'experiment': 'per-layer (W only)', 'bits': 4,
        'weight_quant': 'per-tensor sym', 'accuracy': round(acc_pl, 2),
    })

    print('\n  Running per-channel symmetric weight quantization at 4 bits...')
    net_pc = copy.deepcopy(baseline_net)
    quantize_model_weights_with(
        net_pc, num_bits=4, fn=quantize_weight_symmetric_per_channel)
    acc_pc = evaluate(net_pc)
    print(f'  Per-channel accuracy: {acc_pc:.2f}%')
    results.append({
        'experiment': 'per-channel (W only)', 'bits': 4,
        'weight_quant': 'per-channel sym', 'accuracy': round(acc_pc, 2),
    })

    csv_path = 'results/task_4_experiment3.csv'
    fieldnames = ['experiment', 'bits', 'weight_quant', 'accuracy']
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f'\n==> Results saved to {csv_path}')

    print('\n{:<24} {:>6} {:>18} {:>10}'.format(
        'Experiment', 'Bits', 'Weight Quant', 'Accuracy'))
    print('-' * 62)
    for r in results:
        print('{:<24} {:>6} {:>18} {:>9.2f}%'.format(
            r['experiment'], r['bits'], r['weight_quant'], r['accuracy']))


#  EXPERIMENT 4: Bias quantization ablation (8 bits)

def quantize_model_weights_and_biases(net: nn.Module, num_bits: int) -> None:
    """Quantize weights AND biases of Conv2d, Linear, and BN layers."""
    with torch.no_grad():
        for module in net.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                module.weight.data = quantize_dequantize_minmax(
                    module.weight.data, num_bits)
                if module.bias is not None:
                    module.bias.data = quantize_dequantize_minmax(
                        module.bias.data, num_bits)
            elif isinstance(module, nn.BatchNorm2d):
                module.weight.data = quantize_dequantize_minmax(
                    module.weight.data, num_bits)
                module.bias.data = quantize_dequantize_minmax(
                    module.bias.data, num_bits)


def quantize_model_weights_only(net: nn.Module, num_bits: int) -> None:
    """Quantize ONLY weights (and BN gamma), leaving all biases in FP32."""
    with torch.no_grad():
        for module in net.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                module.weight.data = quantize_dequantize_minmax(
                    module.weight.data, num_bits)
            elif isinstance(module, nn.BatchNorm2d):
                module.weight.data = quantize_dequantize_minmax(
                    module.weight.data, num_bits)


def run_experiment_4():
    os.makedirs('results', exist_ok=True)
    results = []

    baseline_net = load_baseline()
    fp32_acc = evaluate(baseline_net)
    print(f'\nFP32 baseline accuracy: {fp32_acc:.2f}%\n')
    results.append({
        'experiment': 'FP32 baseline', 'bits': 32,
        'bias_quant': 'N/A', 'accuracy': round(fp32_acc, 2),
    })

    calib_loader = make_calibration_loader(num_images=1000)

    print('=' * 60)
    print('Experiment 4: Bias quantization ablation (8 bits)')
    print('Compare accuracy with and without quantizing bias parameters.')
    print('=' * 60)

    # Run 1: weights + biases quantized
    print('\n  Running 8-bit PTQ with biases quantized...')
    acc_with_bias = ptq_minmax(baseline_net, calib_loader, num_bits=8,
                               weight_quant_fn=quantize_model_weights_and_biases)
    print(f'  Accuracy (biases quantized):     {acc_with_bias:.2f}%')
    results.append({
        'experiment': '8-bit PTQ', 'bits': 8,
        'bias_quant': 'quantized', 'accuracy': round(acc_with_bias, 2),
    })

    # Run 2: only weights quantized, biases in FP32
    print('\n  Running 8-bit PTQ with biases in FP32...')
    acc_no_bias = ptq_minmax(baseline_net, calib_loader, num_bits=8,
                             weight_quant_fn=quantize_model_weights_only)
    print(f'  Accuracy (biases in FP32):       {acc_no_bias:.2f}%')
    results.append({
        'experiment': '8-bit PTQ', 'bits': 8,
        'bias_quant': 'FP32', 'accuracy': round(acc_no_bias, 2),
    })

    csv_path = 'results/task_4_experiment4.csv'
    fieldnames = ['experiment', 'bits', 'bias_quant', 'accuracy']
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f'\n==> Results saved to {csv_path}')

    print('\n{:<20} {:>6} {:>14} {:>10}'.format(
        'Experiment', 'Bits', 'Bias Quant', 'Accuracy'))
    print('-' * 54)
    for r in results:
        print('{:<20} {:>6} {:>14} {:>9.2f}%'.format(
            r['experiment'], r['bits'], r['bias_quant'], r['accuracy']))

#  Main
if __name__ == '__main__':
    run_experiment_1()
    run_experiment_2()
    run_experiment_3()
    run_experiment_4()