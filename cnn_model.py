# cnn_model.py
import torch
import torch.nn as nn

class CNNFeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, 3, stride=1, padding=1),   # -> (8, 28, 28)
            nn.ReLU(),
            nn.MaxPool2d(2),                          # -> (8, 14, 14)
            nn.Conv2d(8, 16, 3, stride=1, padding=1), # -> (16, 14, 14)
            nn.ReLU(),
            nn.MaxPool2d(2)                           # -> (16, 7, 7)
        )
        self.flatten = nn.Flatten()

    def forward(self, x):
        x = self.features(x)
        x = self.flatten(x)  
        return x
