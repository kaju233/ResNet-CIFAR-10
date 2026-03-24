## CIFAR-10 ResNet18（PyTorch）

这是一个使用 PyTorch 在 `CIFAR-10` 数据集上训练 `ResNet18` 的示例工程，并提供：
- `train.py`：训练 + 保存最优权重 + 画训练曲线 + 生成 `submission.csv`
- `predict.py`：加载最优权重对测试集推理并生成 `submission.csv`

目录结构
```text
.
├── README.md
├── requirements.txt
├── train.py
├── predict.py
├── models/
│   ├── __init__.py
│   └── resnet.py
└── utils/
    ├── __init__.py
    └── data_loader.py
```

依赖安装
建议使用 Python 3.9+。

```bash
pip install -r requirements.txt
```

训练
```bash
python train.py
```

默认超参：
- `batch_size=256`
- `epochs=100`
- `optimizer=SGD(lr=0.1, momentum=0.9, weight_decay=5e-4)`
- 学习率调度：`CosineAnnealingLR(T_max=100)`

训练输出文件：
- `cifar10_resnet18_best.pth`：最优模型权重
- `training_curve.png`：训练/测试损失与准确率曲线
- `submission.csv`：基于最优权重的测试集预测（带类别名）

数据会自动下载到 `./data`。

推理（生成 submission）
```bash
python predict.py
```

它会加载 `cifar10_resnet18_best.pth` 并生成 `submission.csv`。

