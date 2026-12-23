from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OPTICAL_ROOT = Path.home() / "Desktop" / "KD" / "Dataset" / "paired_crops"

CLASS_NAMES = [
    "no-damage",
    "minor-damage",
    "major-damage",
    "destroyed",
]

REQUIRED_COLUMNS = [
    "sample_id",
    "damage_class",
    "damage_id",
]


class KD3OpticalDataset(Dataset):
    """
    KD-3 optical-only temporal dataset for M1 and M4.

    Inputs:
        optical_pre:  [3, 256, 256], float32 in [0, 1]
        optical_post: [3, 256, 256], float32 in [0, 1]

    Targets:
        label:        four-class damage label, 0-3
        change_label: binary damage label, 0=no damage, 1=damaged

    No SAR files are accessed.
    """

    def __init__(self, metadata_csv):
        self.metadata_csv = Path(metadata_csv)

        if not self.metadata_csv.is_file():
            raise FileNotFoundError(
                f"Metadata CSV not found: {self.metadata_csv}"
            )

        self.df = pd.read_csv(self.metadata_csv)

        missing = [
            column
            for column in REQUIRED_COLUMNS
            if column not in self.df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing required metadata columns: {missing}"
            )

        if self.df[REQUIRED_COLUMNS].isna().any().any():
            raise ValueError(
                "Missing values found in required metadata columns."
            )

        if self.df["sample_id"].duplicated().any():
            raise ValueError("Duplicate sample_id values detected.")

        self.labels = self.df["damage_id"].to_numpy(
            dtype=np.int64
        )

        if not np.isin(self.labels, [0, 1, 2, 3]).all():
            raise ValueError(
                "damage_id must contain only integer labels 0-3."
            )

        expected_labels = {
            name: index
            for index, name in enumerate(CLASS_NAMES)
        }

        for name, label in expected_labels.items():
            observed = self.df.loc[
                self.df["damage_class"] == name,
                "damage_id",
            ]

            if not (observed == label).all():
                raise ValueError(
                    f"Inconsistent damage_class/damage_id mapping: {name}"
                )

        unknown_classes = (
            set(self.df["damage_class"].unique())
            - set(expected_labels)
        )

        if unknown_classes:
            raise ValueError(
                f"Unknown damage classes: {sorted(unknown_classes)}"
            )

    def __len__(self):
        return len(self.df)

    @staticmethod
    def load_optical(sample_id, timepoint):
        if timepoint not in ("pre", "post"):
            raise ValueError(
                f"Invalid optical timepoint: {timepoint}"
            )

        image_path = (
            OPTICAL_ROOT
            / f"optical_{timepoint}"
            / f"{sample_id}.png"
        )

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Optical crop not found: {image_path}"
            )

        with Image.open(image_path) as image:
            if image.mode != "RGB":
                raise ValueError(
                    f"Expected RGB image, found {image.mode}: "
                    f"{image_path}"
                )

            if image.size != (256, 256):
                raise ValueError(
                    f"Expected 256x256 image, found {image.size}: "
                    f"{image_path}"
                )

            array = np.asarray(
                image,
                dtype=np.uint8,
            ).copy()

        array = array.transpose(2, 0, 1)

        array = np.ascontiguousarray(
            array.astype(np.float32) / 255.0
        )

        return torch.from_numpy(array)

    def __getitem__(self, index):
        row = self.df.iloc[index]

        sample_id = row["sample_id"]
        label = int(self.labels[index])

        optical_pre = self.load_optical(
            sample_id,
            "pre",
        )

        optical_post = self.load_optical(
            sample_id,
            "post",
        )

        return {
            "optical_pre": optical_pre,
            "optical_post": optical_post,
            "label": torch.tensor(label, dtype=torch.long),
            "change_label": torch.tensor(
                int(label != 0),
                dtype=torch.float32,
            ),
            "sample_id": sample_id,
        }
