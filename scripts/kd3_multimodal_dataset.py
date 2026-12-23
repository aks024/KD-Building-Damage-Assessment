from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from scripts.kd3_dataset import (
    KD3SARDataset,
    PROJECT_ROOT,
)


OPTICAL_CROP_ROOT = PROJECT_ROOT / "Dataset" / "paired_crops"
OPTICAL_CROP_SIZE = 256


class KD3MultimodalDataset(Dataset):
    """
    KD-3 multimodal temporal dataset.

    Optical inputs:
        optical_pre, optical_post: [3, 256, 256], float32 in [0, 1]

    SAR inputs:
        sar_pre, sar_post: [2, 32, 32], float32
        Independently normalized per crop and channel.

    Targets:
        label:        four-class damage label
        change_label: binary image-level change label
                      0 = no damage
                      1 = damaged

    The binary target is derived from the four-class damage label.
    It is not a pixel-level change mask.
    """

    def __init__(self, metadata_csv):
        self.sar_dataset = KD3SARDataset(metadata_csv)
        self.df = self.sar_dataset.df
        self.labels = self.sar_dataset.labels

    def __len__(self):
        return len(self.sar_dataset)

    @staticmethod
    def load_optical(sample_id, timepoint):
        """Load one existing 256x256 RGB building crop."""

        if timepoint not in ("pre", "post"):
            raise ValueError(
                f"Invalid optical timepoint: {timepoint}"
            )

        image_path = (
            OPTICAL_CROP_ROOT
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
                    f"Expected RGB optical crop, "
                    f"found {image.mode}: {image_path}"
                )

            if image.size != (
                OPTICAL_CROP_SIZE,
                OPTICAL_CROP_SIZE,
            ):
                raise ValueError(
                    f"Expected {OPTICAL_CROP_SIZE}x"
                    f"{OPTICAL_CROP_SIZE} optical crop, "
                    f"found {image.size}: {image_path}"
                )

            array = np.asarray(image, dtype=np.uint8).copy()

        # HWC uint8 -> CHW float32 in [0, 1].
        array = array.transpose(2, 0, 1)
        array = np.ascontiguousarray(
            array.astype(np.float32) / 255.0
        )

        return torch.from_numpy(array)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        sample_id = row["sample_id"]

        optical_pre = self.load_optical(
            sample_id,
            "pre",
        )

        optical_post = self.load_optical(
            sample_id,
            "post",
        )

        sar_sample = self.sar_dataset[index]

        label = sar_sample["label"]

        change_label = torch.tensor(
            int(label.item() != 0),
            dtype=torch.long,
        )

        return {
            "optical_pre": optical_pre,
            "optical_post": optical_post,
            "sar_pre": sar_sample["sar_pre"],
            "sar_post": sar_sample["sar_post"],
            "label": label,
            "change_label": change_label,
            "sample_id": sample_id,
        }
