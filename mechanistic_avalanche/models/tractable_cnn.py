import torch.nn as nn


class MnistCNN(nn.Module):
    def __init__(self, input_channels=1, num_classes=10, hidden_size=128):
        super(MnistCNN, self).__init__()
        self.num_classes = num_classes
        self.input_channels = input_channels
        self.hidden_size = hidden_size
        
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, hidden_size)
        self.head = nn.Linear(hidden_size, num_classes)
        self.relu = nn.ReLU()
        
        nn.init.kaiming_normal_(self.conv1.weight, mode='fan_out', nonlinearity='relu')
        nn.init.kaiming_normal_(self.conv2.weight, mode='fan_out', nonlinearity='relu')
        nn.init.kaiming_normal_(self.fc1.weight, mode='fan_out', nonlinearity='relu')
        nn.init.constant_(self.conv1.bias, 0)
        nn.init.constant_(self.conv2.bias, 0)
        nn.init.constant_(self.fc1.bias, 0)

    def _head_input_dim(self):
        return self.hidden_size

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = x.view(x.size(0), -1)
        h = self.relu(self.fc1(x))
        out = self.head(h)
        return out


__all__ = [
    "MnistCNN",
]