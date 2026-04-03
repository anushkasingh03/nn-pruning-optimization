"""
Task 1: Magnitude-Based Static Pruning
Compatible with the existing main.py / resnet.py codebase.

Usage:
  # 1. First train a baseline model (or use existing checkpoint):
  python train.py

  # 2. Then run this file:
  python task1.py

  Results are saved to results/task1_results.csv and printed to stdout.
"""

import os
import copy
import csv

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.utils.prune as prune
import torchvision
import torchvision.transforms as transforms
from tqdm import tqdm

# ── Import the model exactly as main.py does ──────────────────────────────────
import sys
sys.path.insert(0, os.path.dirname(__file__))
from models.resnet import *


# ══════════════════════════════════════════════════════════════════════════════
#  Device (mirrors main.py logic)
# ══════════════════════════════════════════════════════════════════════════════
if torch.cuda.is_available():
    device = 'cuda'
elif torch.backends.mps.is_available():
    device = 'mps'
else:
    device = 'cpu'
print(f'==> Using device: {device}')


# ══════════════════════════════════════════════════════════════════════════════
#  Data loaders  (same transforms as main.py)
# ══════════════════════════════════════════════════════════════════════════════
transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2023, 0.1994, 0.2010)),
])
transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2023, 0.1994, 0.2010)),
])

trainset = torchvision.datasets.CIFAR10(
    root='./data', train=True, download=True, transform=transform_train)
trainloader = torch.utils.data.DataLoader(
    trainset, batch_size=128, shuffle=True, num_workers=2)

testset = torchvision.datasets.CIFAR10(
    root='./data', train=False, download=True, transform=transform_test)
testloader = torch.utils.data.DataLoader(
    testset, batch_size=100, shuffle=False, num_workers=2)


# ══════════════════════════════════════════════════════════════════════════════
#  Load the pretrained checkpoint saved by main.py
# ══════════════════════════════════════════════════════════════════════════════
def load_baseline() -> nn.Module:
    """Load checkpoint/ckpt.pth written by main.py."""
    net = ResNet18().to(device)
    assert os.path.isdir('checkpoint'), (
        'No checkpoint/ directory found. Run main.py first to train a model.')
    ckpt = torch.load('./checkpoint/ckpt.pth', map_location=device)
    # main.py may wrap with DataParallel; strip the prefix if needed
    state = ckpt['net']
    state = {k.replace('module.', ''): v for k, v in state.items()}
    net.load_state_dict(state)
    print(f'==> Loaded baseline checkpoint  (acc={ckpt["acc"]:.2f}%,'
          f' epoch={ckpt["epoch"]})')
    return net


# ══════════════════════════════════════════════════════════════════════════════
#  Helpers
# ══════════════════════════════════════════════════════════════════════════════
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


def get_sparsity(net: nn.Module) -> float:
    """Fraction of zero weights across all Conv2d and Linear layers."""
    total = zeros = 0
    for m in net.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            total += m.weight.nelement()
            zeros += (m.weight == 0).sum().item()
    return zeros / total if total else 0.0


def count_params(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters())


def finetune(net: nn.Module, epochs: int = 15, lr: float = 0.01) -> float:
    """Fine-tune a pruned model; returns final test accuracy."""
    criterion = nn.CrossEntropyLoss()
    # Only optimise parameters that have gradients (pruned masks are buffers)
    optimizer = optim.SGD(
        filter(lambda p: p.requires_grad, net.parameters()),
        lr=lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

    net.train()
    for epoch in range(epochs):
        pbar = tqdm(trainloader,
                    desc=f'  Fine-tune epoch {epoch+1}/{epochs}',
                    leave=False)
        for inputs, targets in pbar:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            loss = criterion(net(inputs), targets)
            loss.backward()
            optimizer.step()
        scheduler.step()

    return evaluate(net)


# ══════════════════════════════════════════════════════════════════════════════
#  Sub-task 1 & 3 helper: Element-wise global magnitude pruning
# ══════════════════════════════════════════════════════════════════════════════
def apply_elementwise_pruning(net: nn.Module, ratio: float) -> nn.Module:
    """
    Global unstructured (element-wise) magnitude pruning.
    Uses PyTorch's built-in L1Unstructured + global_unstructured.
    The pruning mask is stored in-place; the original tensors are unchanged
    until prune.remove() is called.
    """
    params_to_prune = [
        (m, 'weight')
        for m in net.modules()
        if isinstance(m, (nn.Conv2d, nn.Linear))
    ]
    prune.global_unstructured(
        params_to_prune,
        pruning_method=prune.L1Unstructured,
        amount=ratio,
    )
    return net


# ══════════════════════════════════════════════════════════════════════════════
#  Sub-task 2 helper: Filter-wise structured pruning (ℓ₁-norm criterion)
# ══════════════════════════════════════════════════════════════════════════════
def apply_filter_pruning(net: nn.Module, ratio: float) -> nn.Module:
    """
    Per-layer filter pruning using ℓ₁-norm of each filter (Li et al.).
    dim=0 in ln_structured means we prune along the output-channel dimension.
    NOTE: PyTorch ln_structured zeroes out entire filters but keeps the
    tensor size — actual FLOPs savings require follow-up surgery (see below).
    """
    for m in net.modules():
        if isinstance(m, nn.Conv2d):
            prune.ln_structured(m, name='weight', amount=ratio, n=1, dim=0)
    return net


def estimate_flops_reduction(net: nn.Module,
                              input_size: tuple = (1, 3, 32, 32)) -> float:
    """
    Rough FLOPs reduction estimate from filter pruning:
    fraction of filters zeroed out (averaged over Conv layers).
    For exact FLOPs use thop/fvcore, but this avoids extra dependencies.
    """
    total_filters = pruned_filters = 0
    for m in net.modules():
        if isinstance(m, nn.Conv2d):
            w = m.weight  # shape: [out_ch, in_ch, kH, kW]
            total_filters += w.size(0)
            # A filter is considered pruned if its ℓ₁ norm == 0
            pruned_filters += (w.abs().sum(dim=(1, 2, 3)) == 0).sum().item()
    return pruned_filters / total_filters if total_filters else 0.0


# ══════════════════════════════════════════════════════════════════════════════
#  Sub-task 4: Network Slimming (channel pruning via BN γ regularisation)
# ══════════════════════════════════════════════════════════════════════════════
def train_with_bn_sparsity(net: nn.Module,
                           lambda_s: float = 1e-3,
                           epochs: int = 60,
                           lr: float = 0.01) -> nn.Module:
    """
    Train (or fine-tune) the network with an ℓ₁ penalty on BN scaling factors.
    After training, many γ values will be driven near zero; these channels can
    then be pruned by prune_channels_by_bn_threshold().
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=lr,
                          momentum=0.9, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

    for epoch in range(epochs):
        net.train()
        pbar = tqdm(trainloader,
                    desc=f'  BN-sparse epoch {epoch+1}/{epochs}',
                    leave=False)
        for inputs, targets in pbar:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            loss = criterion(net(inputs), targets)

            # ℓ₁ penalty on all BN weight (γ) parameters
            bn_l1 = sum(
                m.weight.abs().sum()
                for m in net.modules()
                if isinstance(m, nn.BatchNorm2d)
            )
            loss = loss + lambda_s * bn_l1
            loss.backward()
            optimizer.step()
        scheduler.step()

    return net


def get_bn_threshold(net: nn.Module, percentile: float = 30.0) -> float:
    """
    Determine a pruning threshold as the p-th percentile of all |γ| values.
    Channels whose |γ| < threshold will be pruned.
    """
    all_gamma = torch.cat([
        m.weight.abs().flatten()
        for m in net.modules()
        if isinstance(m, nn.BatchNorm2d)
    ])
    return torch.quantile(all_gamma, percentile / 100.0).item()


def prune_channels_by_bn_threshold(net: nn.Module,
                                   threshold: float) -> dict:
    """
    Zero out BN γ (and β) for channels whose |γ| < threshold.
    Returns a dict {layer_name: channels_pruned} for reporting.
    This is a *soft* zeroing — it does not actually remove channels,
    which would require reconstructing the Conv layers.  For CIFAR-10
    evaluation purposes this is sufficient to measure accuracy impact.
    """
    stats = {}
    for name, m in net.named_modules():
        if isinstance(m, nn.BatchNorm2d):
            mask = m.weight.abs() < threshold
            pruned = mask.sum().item()
            with torch.no_grad():
                m.weight[mask] = 0.0
                m.bias[mask] = 0.0
            stats[name] = int(pruned)
    return stats


def get_channel_sparsity(net: nn.Module) -> float:
    """Fraction of BN channels effectively zeroed out (|γ| == 0)."""
    total = pruned = 0
    for m in net.modules():
        if isinstance(m, nn.BatchNorm2d):
            total += m.weight.numel()
            pruned += (m.weight == 0).sum().item()
    return pruned / total if total else 0.0


# ══════════════════════════════════════════════════════════════════════════════
#  Main experiment runner
# ══════════════════════════════════════════════════════════════════════════════
def run_task1():
    os.makedirs('results', exist_ok=True)
    results = []   # list of dicts → saved to CSV at the end

    baseline_net = load_baseline()
    baseline_acc = evaluate(baseline_net)
    print(f'\nBaseline accuracy: {baseline_acc:.2f}%\n')
    results.append({
        'method': 'Baseline', 'ratio': 0.0,
        'sparsity': 0.0, 'flops_reduction': 0.0,
        'acc_after_prune': baseline_acc, 'acc_after_finetune': baseline_acc,
    })

    # ── Sub-task 1 & 3: Element-wise pruning + fine-tune ──────────────────
    print('=' * 60)
    print('Sub-task 1: Element-wise global magnitude pruning')
    print('=' * 60)
    for p in [0.3, 0.5, 0.7, 0.9]:
        print(f'\n  pruning ratio p = {p}')
        net = copy.deepcopy(baseline_net)
        net = apply_elementwise_pruning(net, ratio=p)
        sparsity = get_sparsity(net)
        acc_pruned = evaluate(net)
        print(f'  Sparsity={sparsity:.3f}  Acc after prune={acc_pruned:.2f}%')

        # Sub-task 3: fine-tune
        net_ft = copy.deepcopy(net)
        acc_ft = finetune(net_ft, epochs=15, lr=0.01)
        print(f'  Acc after fine-tune={acc_ft:.2f}%')

        results.append({
            'method': 'Element-wise', 'ratio': p,
            'sparsity': round(sparsity, 4), 'flops_reduction': 'N/A',
            'acc_after_prune': round(acc_pruned, 2),
            'acc_after_finetune': round(acc_ft, 2),
        })

    # ── Sub-task 2: Filter-wise (ℓ₁-norm) pruning ────────────────────────
    print('\n' + '=' * 60)
    print('Sub-task 2: Filter-wise ℓ₁-norm structured pruning')
    print('=' * 60)
    for p in [0.3, 0.5, 0.7, 0.9]:
        print(f'\n  pruning ratio p = {p}')
        net = copy.deepcopy(baseline_net)
        net = apply_filter_pruning(net, ratio=p)
        flops_red = estimate_flops_reduction(net)
        acc_pruned = evaluate(net)
        print(f'  Estimated FLOPs reduction={flops_red:.2%}'
              f'  Acc after prune={acc_pruned:.2f}%')

        # Sub-task 3: fine-tune
        net_ft = copy.deepcopy(net)
        acc_ft = finetune(net_ft, epochs=15, lr=0.01)
        print(f'  Acc after fine-tune={acc_ft:.2f}%')

        results.append({
            'method': 'Filter-wise', 'ratio': p,
            'sparsity': 'N/A',
            'flops_reduction': round(flops_red, 4),
            'acc_after_prune': round(acc_pruned, 2),
            'acc_after_finetune': round(acc_ft, 2),
        })

    # ── Sub-task 4: Network Slimming (BN γ sparsity) ─────────────────────
    print('\n' + '=' * 60)
    print('Sub-task 4: Network Slimming (BN ℓ₁ regularisation)')
    print('=' * 60)
    for lam in [1e-4, 1e-3, 1e-2]:
        print(f'\n  lambda_s = {lam:.0e}')
        net = copy.deepcopy(baseline_net)
        net = train_with_bn_sparsity(net, lambda_s=lam, epochs=60, lr=0.01)

        # Choose threshold automatically (prune bottom-30% of |γ|)
        threshold = get_bn_threshold(net, percentile=30.0)
        prune_stats = prune_channels_by_bn_threshold(net, threshold)
        ch_sparsity = get_channel_sparsity(net)
        acc_pruned = evaluate(net)
        total_pruned = sum(prune_stats.values())
        print(f'  threshold={threshold:.4f}  channels pruned={total_pruned}'
              f'  channel sparsity={ch_sparsity:.3f}'
              f'  Acc={acc_pruned:.2f}%')

        # Fine-tune after channel zeroing
        acc_ft = finetune(net, epochs=15, lr=0.005)
        print(f'  Acc after fine-tune={acc_ft:.2f}%')

        results.append({
            'method': f'NetworkSlimming_lam{lam:.0e}', 'ratio': lam,
            'sparsity': round(ch_sparsity, 4),
            'flops_reduction': 'N/A (soft)',
            'acc_after_prune': round(acc_pruned, 2),
            'acc_after_finetune': round(acc_ft, 2),
        })

    # ── Save results to CSV ───────────────────────────────────────────────
    csv_path = 'results/task1_results.csv'
    fieldnames = ['method', 'ratio', 'sparsity', 'flops_reduction',
                  'acc_after_prune', 'acc_after_finetune']
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f'\n==> Results saved to {csv_path}')
    print('\n{:<30} {:>6} {:>10} {:>16} {:>16} {:>18}'.format(
        'Method', 'Ratio', 'Sparsity', 'FLOPs Reduc.',
        'Acc (pruned)', 'Acc (fine-tuned)'))
    print('-' * 100)
    for r in results:
        print('{:<30} {:>6} {:>10} {:>16} {:>16} {:>18}'.format(
            r['method'], str(r['ratio']), str(r['sparsity']),
            str(r['flops_reduction']),
            str(r['acc_after_prune']), str(r['acc_after_finetune'])))


if __name__ == '__main__':
    run_task1()