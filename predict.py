"""
预测脚本：加载 `train.py` 训练出来的最优权重，对 CIFAR-10 测试集做预测，
并生成 `submission.csv`。

用法：
    python predict.py
"""

from __future__ import annotations

import torch

from models.resnet import resnet18
from utils.data_loader import get_loaders


def generate_submission(
    weight_path: str = "cifar10_resnet18_best.pth",
    output_path: str = "submission.csv",
) -> None:
    """对测试集做推理并写入 submission 文件。"""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # get_loaders 返回 (train_loader, test_loader, classes)
    # 预测阶段只需要 test_loader 和类别名
    _, test_loader, classes = get_loaders()

    model = resnet18().to(device)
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


if __name__ == "__main__":
    generate_submission()