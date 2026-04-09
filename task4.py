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


if __name__ == '__main__':
    run_experiment_1()