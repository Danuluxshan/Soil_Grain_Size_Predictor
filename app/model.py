import torch
import torch.nn as nn
from torchvision import models

class SoilGrainNet(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = models.efficientnet_b0(weights=None)
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1280, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 11)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        raw = self.regressor(x)
        out = torch.cumsum(torch.softmax(raw, dim=1), dim=1) * 100
        return out

def load_model(path='soil_grain_model.pth', device='cpu'):
    model = SoilGrainNet()
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model