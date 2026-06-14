import torch
import torch.nn as nn

from src.models.lstm_model import LSTMModel
from src.models.image_encoder import ImageEncoder


class MultimodalModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.sensor_encoder = LSTMModel()
        self.image_encoder = ImageEncoder()

        self.fusion = nn.Sequential(
            nn.Linear(576, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(
        self,
        sensor_data,
        image
    ):
        sensor_pred, sensor_features = self.sensor_encoder(
            sensor_data
        )

        image_features = self.image_encoder(
            image
        )

        combined = torch.cat(
            [
                sensor_features,
                image_features
            ],
            dim=1
        )

        output = self.fusion(
            combined
        )

        return output.squeeze()