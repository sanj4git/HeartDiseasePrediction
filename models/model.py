import torch.nn as nn

class HeartDiseaseModel(nn.Module):

    def __init__(self, input_size : int):
        super(HeartDiseaseModel, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)