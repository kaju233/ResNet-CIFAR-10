"""
训练脚本：在 CIFAR-10 上训练 ResNet-18，并输出：
- 最优模型权重：`cifar10_resnet18_best.pth`
- 训练曲线图：`training_curve.png`
- 提交格式预测：`submission.csv`

说明：
1. 数据会下载到 `./data`（默认值可在 `utils/data_loader.py` 调整）。
2. 本脚本尽量复刻你原始 `代码.py` 的训练逻辑与超参。
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from matplotlib import pyplot as plt
from torch.optim.lr_scheduler import CosineAnnealingLR

from models.resnet import resnet18
from utils.data_loader import get_loaders


def generate_submission(
    model: nn.Module,
    device: torch.device,
    test_loader: torch.utils.data.DataLoader,
    classes: list[str],
    weight_path: str = "cifar10_resnet18_best.pth",
    output_path: str = "submission.csv",
) -> None:
    """
    加载最优权重，对测试集预测并写入 Kaggle/比赛常用的 submission.csv。

    注意：CIFAR-10 在 torchvision 里属于“带标签的数据集”，因此这里的 submission
    本质上是“用测试集标签做评估用的预测文件”（不是无标签推理）。
    """

    model.load_state_dict(torch.load(weight_path, map_location=device))
    model.eval()

    all_preds: list[int] = []
    with torch.no_grad():
        for inputs, _ in test_loader:
            outputs = model(inputs.to(device))
            _, preds = outputs.max(1)
            all_preds.extend(preds.cpu().numpy().tolist())

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("id,label\n")
        for i, pred_idx in enumerate(all_preds):
            f.write(f"{i},{classes[pred_idx]}\n")

    print(f"Submission file generated: {output_path}")


def main() -> None:
    # 固定随机种子（提高可复现性）
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # DataLoader
    train_loader, test_loader, classes = get_loaders()

    # 模型与训练组件
    model = resnet18().to(device)
    criterion = nn.CrossEntropyLoss()

    optimizer = optim.SGD(
        model.parameters(),
        lr=0.1,
        momentum=0.9,
        weight_decay=5e-4,
    )

    # 学习率调度：与原始代码保持一致（T_max=200，尽管训练 epochs=100）
    scheduler = CosineAnnealingLR(optimizer, T_max=200)

    def train_one_epoch(epoch: int) -> tuple[float, float]:
        """
        单个 epoch 训练。

        返回：
            (avg_loss, acc_percent)
        """

        model.train()
        train_loss_sum = 0.0
        correct = 0
        total = 0

        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            # 反向传播与参数更新
            loss.backward()
            optimizer.step()

            # 统计
            train_loss_sum += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            # 每隔一段输出一次训练状态
            if batch_idx % 100 == 0:
                print(
                    f"Epoch: {epoch} | Batch: {batch_idx}/{len(train_loader)} | "
                    f"Loss: {loss.item():.3f} | Acc: {100.0 * correct / total:.2f}%"
                )

        # 每个 epoch 末尾更新学习率
        scheduler.step()

        avg_loss = train_loss_sum / (batch_idx + 1)
        acc = 100.0 * correct / total
        return avg_loss, acc

    def evaluate(epoch: int) -> tuple[float, float]:
        """
        单个 epoch 测试/验证。

        返回：
            (avg_loss, acc_percent)
        """

        model.eval()
        test_loss_sum = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for batch_idx, (inputs, targets) in enumerate(test_loader):
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)

                test_loss_sum += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()

        avg_loss = test_loss_sum / (batch_idx + 1)
        acc = 100.0 * correct / total
        print(f"Test Epoch: {epoch} | Loss: {avg_loss:.3f} | Acc: {acc:.2f}%")
        return avg_loss, acc

    # 训练主循环
    epochs = 100
    best_acc = 0.0

    train_losses: list[float] = []
    test_losses: list[float] = []
    train_accs: list[float] = []
    test_accs: list[float] = []

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(epoch)
        test_loss, test_acc = evaluate(epoch)

        train_losses.append(train_loss)
        test_losses.append(test_loss)
        train_accs.append(train_acc)
        test_accs.append(test_acc)

        if test_acc > best_acc:
            print(f"Saving best model with accuracy: {test_acc:.2f}%")
            torch.save(model.state_dict(), "cifar10_resnet18_best.pth")
            best_acc = test_acc

    # 画曲线（与原始代码一致：保存训练曲线并展示）
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label="Train Loss")
    plt.plot(test_losses, label="Test Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label="Train Acc")
    plt.plot(test_accs, label="Test Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()

    plt.savefig("training_curve.png")
    plt.show()

    # 基于最优模型生成 submission.csv
    generate_submission(model, device, test_loader, classes)


if __name__ == "__main__":
    main()

