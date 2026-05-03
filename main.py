import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.backends.cudnn as cudnn

import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import os
import argparse

from models import *
from utils import progress_bar

parser = argparse.ArgumentParser(description='PyTorch CIFAR10 Training')
parser.add_argument('--lr', default=0.1, type=float, help='learning rate')
parser.add_argument('--resume', '-r', action='store_true',
                    help='resume from checkpoint')
parser.add_argument('--lambda-gl', default=0.0, type=float, help='Group LASSO regularization strength')
parser.add_argument('--group-type', default='filter', type=str, choices=['filter', 'channel'], help='Group type for Group LASSO')               
args = parser.parse_args()

lambda_tag = str(args.lambda_gl).replace('.', 'p').replace('-', 'm')
save_dir = os.path.join('./checkpoint', f'VGGlambda_gl_{lambda_tag}_{args.group_type}')
os.makedirs(save_dir, exist_ok=True)


best_ckpt_path = os.path.join(save_dir, 'ckpt_best.pth')
last_ckpt_path = os.path.join(save_dir, 'ckpt_last.pth')
history_path = os.path.join(save_dir, 'history.pth')
loss_plot_path = os.path.join(save_dir, 'loss_curve.png')
acc_plot_path = os.path.join(save_dir, 'acc_curve.png')

device = 'cuda' if torch.cuda.is_available() else 'cpu'
best_acc = 0  # best test accuracy
start_epoch = 0  # start from epoch 0 or last checkpoint epoch



# Data
print('==> Preparing data..')
transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])

trainset = torchvision.datasets.CIFAR10(
    root='./data', train=True, download=True, transform=transform_train)
trainloader = torch.utils.data.DataLoader(
    trainset, batch_size=128, shuffle=True, num_workers=2)

testset = torchvision.datasets.CIFAR10(
    root='./data', train=False, download=True, transform=transform_test)
testloader = torch.utils.data.DataLoader(
    testset, batch_size=100, shuffle=False, num_workers=2)

classes = ('plane', 'car', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck')

# Model
print('==> Building model..')
net = VGG('VGG16')
#net = ResNet18()
# net = PreActResNet18()
# net = GoogLeNet()
# net = DenseNet121()
# net = ResNeXt29_2x64d()
# net = MobileNet()
# net = MobileNetV2()
# net = DPN92()
# net = ShuffleNetG2()
# net = SENet18()
# net = ShuffleNetV2(1)
# net = EfficientNetB0()
# net = RegNetX_200MF()
# net = SimpleDLA()
net = net.to(device)
if device == 'cuda':
    net = torch.nn.DataParallel(net)
    cudnn.benchmark = True

if args.resume:
    # Load checkpoint.
    print('==> Resuming from checkpoint..')
    assert os.path.isdir('checkpoint'), 'Error: no checkpoint directory found!'
    checkpoint = torch.load('./checkpoint/ckpt.pth')
    net.load_state_dict(checkpoint['net'])
    best_acc = checkpoint['acc']
    start_epoch = checkpoint['epoch']

criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(net.parameters(), lr=args.lr,
                      momentum=0.9, weight_decay=5e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)

history = {
    'train_loss': [],
    'train_acc': [],
    'test_loss': [],
    'test_acc': [],
}

def save_curves(history, loss_plot_path, acc_plot_path):
    # Loss curve
    plt.figure()
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['test_loss'], label='Test Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Loss Curve')
    plt.legend()
    plt.grid(True)
    plt.savefig(loss_plot_path)
    plt.close()

    # Accuracy curve
    plt.figure()
    plt.plot(history['train_acc'], label='Train Acc')
    plt.plot(history['test_acc'], label='Test Acc')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title('Accuracy Curve')
    plt.legend()
    plt.grid(True)
    plt.savefig(acc_plot_path)
    plt.close()

def group_lasso_penalty(model, group_type='filter'):
    reg = 0.0
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            W = m.weight
            if group_type == 'filter':
                groups = W.view(W.size(0), -1)
            elif group_type == 'channel':
                groups = W.permute(1, 0, 2, 3).contiguous().view(W.size(1), -1)
            reg = reg + groups.norm(p=2, dim=1).sum()
    return reg

# Training
def train(epoch):
    print('\nEpoch: %d' % epoch)
    net.train()
    train_loss = 0
    correct = 0
    total = 0

    for batch_idx, (inputs, targets) in enumerate(trainloader):
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = net(inputs)

        ce_loss = criterion(outputs, targets)
        gl_loss = group_lasso_penalty(net, group_type=args.group_type)
        loss = ce_loss + args.lambda_gl * gl_loss

        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

        progress_bar(
            batch_idx,
            len(trainloader),
            'Loss: %.3f | Acc: %.3f%% (%d/%d)'
            % (train_loss / (batch_idx + 1), 100. * correct / total, correct, total)
        )

    avg_train_loss = train_loss / len(trainloader)
    train_acc = 100. * correct / total
    return avg_train_loss, train_acc


def test(epoch):
    global best_acc
    net.eval()
    test_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(testloader):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = net(inputs)
            loss = criterion(outputs, targets)

            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            progress_bar(
                batch_idx,
                len(testloader),
                'Loss: %.3f | Acc: %.3f%% (%d/%d)'
                % (test_loss / (batch_idx + 1), 100. * correct / total, correct, total)
            )

    avg_test_loss = test_loss / len(testloader)
    acc = 100. * correct / total

    
    state_last = {
    'net': net.state_dict(),
    'acc': acc,
    'best_acc': best_acc,
    'epoch': epoch,
    'lambda_gl': args.lambda_gl,
    'group_type': args.group_type,
}

    
    if acc > best_acc:
        print('Saving best checkpoint..')
        best_acc = acc
        state_best = {
            'net': net.state_dict(),
            'acc': acc,
            'best_acc': best_acc,
            'epoch': epoch,
            'history': history,
            'lambda_gl': args.lambda_gl,
            'group_type': args.group_type,
        }
        torch.save(state_best, best_ckpt_path)

    return avg_test_loss, acc

for epoch in range(start_epoch, start_epoch + 20):
    train_loss, train_acc = train(epoch)
    test_loss, test_acc = test(epoch)

    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['test_loss'].append(test_loss)
    history['test_acc'].append(test_acc)

    # 单独存 history
    torch.save(history, history_path)

    # 每个 epoch 更新曲线图
    save_curves(history, loss_plot_path, acc_plot_path)

    scheduler.step()

print('Finished Training')
print(f'Best accuracy: {best_acc:.2f}%')
print(f'Results saved to: {save_dir}')