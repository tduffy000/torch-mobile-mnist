import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.mobile_optimizer import optimize_for_mobile
from torchvision.datasets import MNIST

from model import MNISTModel

ROOT = Path(__file__).resolve().parent
DEFAULT_TARGET_PATH = ROOT / 'data' / 'mnist'
ARTIFACT_PATH = ROOT / 'artifacts'
MEAN, STD = 0.1307, 0.3081


def get_loaders(target_path, batch_size=128):
    def loader(train):
        mnist = MNIST(str(target_path), train=train, download=True)
        # Keep raw pixels until after augmentation so padding stays black.
        dataset = TensorDataset(mnist.data.unsqueeze(1), mnist.targets)
        return DataLoader(dataset, batch_size=batch_size, shuffle=train)

    return loader(True), loader(False)


def augment(images):
    # Vary tilt, size and position independently for each drawing.
    n = len(images)
    angles = torch.empty(n).uniform_(-math.pi / 15, math.pi / 15)
    scale = torch.empty(n).uniform_(0.9, 1.1)
    c, s = angles.cos() * scale, angles.sin() * scale
    theta = torch.empty(n, 2, 3)
    theta[:, 0, 0], theta[:, 0, 1] = c, -s
    theta[:, 1, 0], theta[:, 1, 1] = s, c
    theta[:, :, 2].uniform_(-0.1, 0.1)
    grid = F.affine_grid(theta, images.size(), align_corners=False)
    return F.grid_sample(images, grid, align_corners=False)


def train_epoch(model, optimizer, loader, scheduler):
    model.train()
    total_loss = 0.0
    for images, labels in loader:
        pixels = augment(images.float() / 255)
        optimizer.zero_grad()
        output = model((pixels - MEAN) / STD)
        loss = F.nll_loss(output, labels)
        loss.backward()
        optimizer.step()
        scheduler.step()
        total_loss += loss.item() * len(labels)
    return total_loss / len(loader.dataset)


def evaluate(model, loader):
    # On Apple Silicon with torch 1.9, no_grad selects an incorrect first
    # convolution for this eager model. The default path matches float64.
    model.eval()
    correct = 0
    for images, labels in loader:
        output = model((images.float() / 255 - MEAN) / STD)
        correct += (output.argmax(dim=1) == labels).sum().item()
    total = len(loader.dataset)
    print(f'MNIST test accuracy: {correct}/{total} ({correct / total:.2%})')
    return correct / total


def store_models(model):
    directory = ARTIFACT_PATH / str(int(time.time()))
    directory.mkdir(parents=True)
    model.eval()
    torch.save(model, directory / 'full_model.pt')
    torch.backends.quantized.engine = 'qnnpack'
    quantized = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    traced = torch.jit.trace(quantized, torch.zeros(1, 1, 28, 28))
    path = directory / 'mobile_model.pt'
    optimize_for_mobile(traced).save(str(path))
    print(f'Exported {path}')
    return path


def run(args):
    torch.manual_seed(42)
    train_loader, test_loader = get_loaders(args.download_path)
    model = MNISTModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=len(train_loader)
    )
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, optimizer, train_loader, scheduler)
        print(f'Epoch {epoch}/{args.epochs} training loss {loss:.4f}', flush=True)

    evaluate(model, test_loader)
    if args.freeze:
        path = store_models(model)
        print('Reloaded mobile model')
        # Dynamic quantization depends on batch ranges. Android predicts one digit at a time.
        with torch.no_grad():
            evaluate(torch.jit.load(str(path)), DataLoader(test_loader.dataset, batch_size=1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--lr', type=float, default=0.003, help='Peak learning rate')
    parser.add_argument('--download_path', type=Path, default=DEFAULT_TARGET_PATH)
    parser.add_argument('--freeze', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args)
