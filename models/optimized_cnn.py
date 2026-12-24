"""Task 3 轻量化方向：在保持三层卷积结构的前提下减少参数量。

相对 SimpleCNN 的改动：
1. 三组卷积后使用 BatchNorm，稳定训练（数据量小，128×128 输入）；
2. 把分类头的 128 维全连接层（约占 SimpleCNN 99% 的参数）换成
   AdaptiveAvgPool2d(1, 1) + 单层 Linear(64, num_classes)，同时保留
   一层 64→64 的卷积补充表达能力；
3. 通道数保持 16/32/64，与 SimpleCNN 逐层一致，便于对比。
"""
import torch.nn as nn


class OptimizedCNN(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        """输入 [N, 3, H, W]，输出 [N, num_classes] 的 logits。"""
        return self.classifier(self.features(x))