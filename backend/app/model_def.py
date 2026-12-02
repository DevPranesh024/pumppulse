"""CNN architecture. Must be identical to the PumpCNN class in ml/03_train_cnn.py."""
import torch.nn as nn


class PumpCNN(nn.Module):
    def __init__(self):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out),
                                 nn.ReLU(), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(1, 16), block(16, 32), block(32, 64), block(64, 128))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 1))

    def forward(self, x):
        # x: (batch, 1, n_mels, frames) -> one logit per clip (positive = abnormal)
        return self.classifier(self.pool(self.features(x))).squeeze(1)
