import numpy as np
import rasterio
import torch

from rasterio.windows import Window

from scripts.kd3_dataset import (
    KD3SARDataset,
    SAR_CROP_SIZE,
    resolve_path,
)

# Calculated exclusively from the KD3 training split.
SAR_MEAN = np.array(
    [-8.266116, -14.919913],
    dtype=np.float32,
)

SAR_STD = np.array(
    [3.989205, 3.663499],
    dtype=np.float32,
)


class KD3SARSharedNormDataset(KD3SARDataset):
    """
    KD3 SAR dataset using shared per-channel normalization.

    The same training-derived mean and standard deviation
    are applied to both pre- and post-disaster SAR crops.
    """

    @staticmethod
    def load_sar(path, center_row, center_col):
        sar_path = resolve_path(path)

        if not sar_path.exists():
            raise FileNotFoundError(
                f"SAR image not found: {sar_path}"
            )

        row = int(round(float(center_row)))
        col = int(round(float(center_col)))

        half = SAR_CROP_SIZE // 2
        row1, col1 = row - half, col - half
        row2, col2 = row1 + SAR_CROP_SIZE, col1 + SAR_CROP_SIZE

        with rasterio.open(sar_path) as src:
            if src.count != 2:
                raise ValueError(
                    f"Expected 2 SAR bands, found {src.count}: "
                    f"{sar_path}"
                )

            if (
                row1 < 0 or col1 < 0
                or row2 > src.height or col2 > src.width
            ):
                raise RuntimeError(
                    f"SAR crop outside image bounds: {sar_path}"
                )

            window = Window(
                col1, row1, SAR_CROP_SIZE, SAR_CROP_SIZE
            )

            sar = src.read(
                window=window,
                out_dtype="float32",
            )

        if sar.shape != (2, SAR_CROP_SIZE, SAR_CROP_SIZE):
            raise RuntimeError(
                f"Unexpected SAR crop shape: {sar.shape}"
            )

        sar = np.nan_to_num(
            sar,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        normalized = (
            sar - SAR_MEAN[:, None, None]
        ) / SAR_STD[:, None, None]

        return torch.from_numpy(
            normalized.copy()
        ).float()
