import torch
from torch.utils.data import Dataset
import numpy as np
class NasaDataset(Dataset):

    def __init__(
        self,
        dataframe,
        sequence_length=30
        
    ):
        
        self.sequence_length = sequence_length

        self.samples = []

        sensor_cols = [
            col
            for col in dataframe.columns
            if "sensor_" in col
        ]

        for engine_id in dataframe["engine_id"].unique():

            engine_data = dataframe[
                dataframe["engine_id"] == engine_id
            ]

            engine_data = engine_data.reset_index(
                drop=True
            )

            for i in range(
                len(engine_data)
                - sequence_length
            ):

                sequence = (
                    engine_data
                    .iloc[
                        i : i + sequence_length
                    ][sensor_cols]
                    .values
                )

                target = (
                    engine_data
                    .iloc[
                        i + sequence_length
                    ]["RUL"]
                )

                self.samples.append(
                    (sequence, target)
                )
    def __len__(self):
     return len(self.samples)
    def __getitem__(self, idx):

        sequence, target = self.samples[idx]

        sequence = torch.tensor(
            sequence,
            dtype=torch.float32
        )

        target = torch.tensor(
            target,
            dtype=torch.float32
        )

        return sequence, target