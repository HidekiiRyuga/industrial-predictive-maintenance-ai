import torch
import torch.nn as nn
class LSTMModel(nn.Module):

    def __init__(
        self,
        input_size=21,
        hidden_size=64,
        num_layers=2
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        self.fc = nn.Linear(
    hidden_size,
    1   
)
        self.feature_layer = nn.Linear(
    hidden_size,
    64,
    1
)
    def forward(self, x):

        lstm_out, (hidden, cell) = self.lstm(x)

        last_hidden = hidden[-1]

        features = self.feature_layer(
            last_hidden
        )

        output = self.fc(
            features
        )

        return output.squeeze(), features
