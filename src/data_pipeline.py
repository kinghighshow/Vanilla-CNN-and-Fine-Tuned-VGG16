import hashlib
import os
import pathlib
import shutil

import numpy as np
import pandas as pd
from PIL import Image
import keras


class DogsCatsData:
    CLASSES = ("cat", "dog")
    SPLITS = {"train": (0, 1000), "validation": (1000, 1500), "test": (1500, 2500)}

    def __init__(self, original_dir, small_dir, image_size=(180, 180), batch_size=32, seed=42):
        self.original_dir = pathlib.Path(original_dir)
        self.small_dir = pathlib.Path(small_dir)
        self.image_size = image_size
        self.batch_size = batch_size
        self.seed = seed

    def build_subset(self):
        for split, (start, end) in self.SPLITS.items():
            for category in self.CLASSES:
                target = self.small_dir / split / category
                os.makedirs(target, exist_ok=True)
                for i in range(start, end):
                    fname = f"{category}.{i}.jpg"
                    if not (target / fname).exists():
                        shutil.copyfile(self.original_dir / fname, target / fname)
        return self.split_counts()

    def split_counts(self):
        rows = [
            {"split": split, "label": category,
             "images": len(list((self.small_dir / split / category).glob("*.jpg")))}
            for split in self.SPLITS for category in self.CLASSES
        ]
        return pd.DataFrame(rows)

    def file_table(self):
        rows = []
        for split in self.SPLITS:
            for category in self.CLASSES:
                for path in sorted((self.small_dir / split / category).glob("*.jpg")):
                    raw = path.read_bytes()
                    with Image.open(path) as img:
                        width, height = img.size
                        mode, fmt = img.mode, img.format
                        pixels = np.asarray(img.convert("RGB").resize((64, 64)), dtype=np.float32)
                    rows.append({
                        "split": split, "label": category, "file": path.name, "path": str(path),
                        "width": width, "height": height, "mode": mode, "format": fmt,
                        "size_kb": len(raw) / 1024,
                        "red": pixels[..., 0].mean(), "green": pixels[..., 1].mean(),
                        "blue": pixels[..., 2].mean(), "brightness": pixels.mean(),
                        "contrast": pixels.std(),
                        "md5": hashlib.md5(raw).hexdigest(),
                    })
        table = pd.DataFrame(rows)
        table["aspect_ratio"] = table["width"] / table["height"]
        table["megapixels"] = table["width"] * table["height"] / 1e6
        return table

    def load_datasets(self):
        common = dict(image_size=self.image_size, batch_size=self.batch_size, label_mode="binary")
        train = keras.utils.image_dataset_from_directory(
            self.small_dir / "train", shuffle=True, seed=self.seed, **common)
        validation = keras.utils.image_dataset_from_directory(
            self.small_dir / "validation", shuffle=False, **common)
        test = keras.utils.image_dataset_from_directory(
            self.small_dir / "test", shuffle=False, **common)
        return {"train": train, "validation": validation, "test": test}

    @staticmethod
    def unbatch_labels(dataset):
        return np.concatenate([y.numpy().ravel() for _, y in dataset]).astype(int)
