import os
import pandas as pd

from PIL import Image

from torch.utils.data import Dataset
class ImageDataset(Dataset):

    def __init__(
        self,
        csv_file,
        image_dir,
        transform=None
    ):

        self.df = pd.read_csv(csv_file)

        self.image_dir = image_dir

        self.transform = transform
    
    def __len__(self):

        return len(self.df)
    
    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        image_path = os.path.join(
            self.image_dir,
            row["image"]
        )

        image = Image.open(
            image_path
        ).convert("RGB")

        label = row["RUL"]

        if self.transform:

            image = self.transform(
                image
            )

        return image, label