import os
from pathlib import Path
import gc
import sys

import numpy as np
import rasterio
import torch
from PIL import Image
from rasterio.windows import Window

# =========================================================
# PATHS AND INFERENCE CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(os.environ.get("KD_PROJECT_ROOT", str(Path(__file__).resolve().parents[2])))

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

KD_ROOT = Path(os.environ.get("KD_DATA_ROOT", str(Path.home() / "Desktop" / "KD")))

DATASET_ROOT = KD_ROOT / "Dataset"
OPTICAL_CROP_ROOT = DATASET_ROOT / "paired_crops"

CHECKPOINTS = {
    "M3": PROJECT_ROOT / "results/m3_continuation/best.pt",
    "M4": PROJECT_ROOT / "results/M4_optical_KD/best.pt",
    "M5": PROJECT_ROOT / "results/M5_sar_KD_v3/best.pt",
}

CLASS_NAMES = [
    "no-damage",
    "minor-damage",
    "major-damage",
    "destroyed",
]

OPTICAL_SIZE = 256
SAR_SIZE = 32

SAR_MEAN = np.array(
    [-8.266116, -14.919913],
    dtype=np.float32,
)

SAR_STD = np.array(
    [3.989205, 3.663499],
    dtype=np.float32,
)

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

# Keep only one loaded model to limit memory usage.
_active_model_id = None
_active_model = None


# =========================================================
# DATA PATH RESOLUTION
# =========================================================

def resolve_kd_path(relative_path):
    path = Path(relative_path)

    if path.is_absolute():
        resolved = path.resolve()
    else:
        resolved = (KD_ROOT / path).resolve()

    try:
        resolved.relative_to(KD_ROOT.resolve())
    except ValueError:
        raise ValueError(
            "Dataset path is outside the KD dataset directory."
        )

    if not resolved.is_file():
        raise FileNotFoundError(
            f"Dataset file not found: {resolved}"
        )

    return resolved


# =========================================================
# OPTICAL PREPROCESSING
# =========================================================

def load_optical(sample_id, timepoint):
    if timepoint not in ("pre", "post"):
        raise ValueError("Invalid optical timepoint.")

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
                f"Expected RGB optical crop, found {image.mode}."
            )

        if image.size != (OPTICAL_SIZE, OPTICAL_SIZE):
            raise ValueError(
                f"Expected 256x256 optical crop, found {image.size}."
            )

        array = np.asarray(image, dtype=np.uint8).copy()

    # HWC uint8 -> CHW float32 in [0, 1].
    array = array.transpose(2, 0, 1)
    array = np.ascontiguousarray(
        array.astype(np.float32) / 255.0
    )

    return torch.from_numpy(array)


def prepare_uploaded_optical(image, name="optical image"):
    """
    Convert an uploaded RGB optical crop into the exact M3/M4 input.

    Expected input:
        HWC RGB, 256 x 256.

    Output:
        CHW float32 tensor in [0, 1].
    """

    if isinstance(image, Image.Image):
        image = image.convert("RGB")
        array = np.asarray(image).copy()
    else:
        array = np.asarray(image)

    if array.ndim != 3:
        raise ValueError(
            f"{name} must be a three-dimensional RGB image."
        )

    # Accept either HWC RGB or CHW RGB.
    if array.shape == (3, OPTICAL_SIZE, OPTICAL_SIZE):
        array = np.transpose(array, (1, 2, 0))

    if array.shape != (OPTICAL_SIZE, OPTICAL_SIZE, 3):
        raise ValueError(
            f"{name} must have shape "
            f"(256, 256, 3); received {array.shape}."
        )

    if not np.isfinite(array).all():
        raise ValueError(
            f"{name} contains NaN or infinite values."
        )

    # Uploaded PNG/JPEG imagery is expected to be in [0, 255].
    if array.dtype == np.uint8:
        optical = array.astype(np.float32) / 255.0
    else:
        optical = array.astype(np.float32)

        if optical.max() > 1.0:
            if optical.min() < 0.0 or optical.max() > 255.0:
                raise ValueError(
                    f"{name} values must be in [0, 1] or [0, 255]."
                )

            optical = optical / 255.0

        elif optical.min() < 0.0:
            raise ValueError(
                f"{name} contains negative pixel values."
            )

    optical = np.transpose(optical, (2, 0, 1))
    optical = np.ascontiguousarray(optical, dtype=np.float32)

    return torch.from_numpy(optical)


# =========================================================
# RAW SAR CROP EXTRACTION
# =========================================================

def load_raw_sar(path, center_row, center_col):
    row = int(round(float(center_row)))
    col = int(round(float(center_col)))

    half = SAR_SIZE // 2

    row1 = row - half
    col1 = col - half
    row2 = row1 + SAR_SIZE
    col2 = col1 + SAR_SIZE

    with rasterio.open(path) as source:
        if source.count != 2:
            raise ValueError(
                f"Expected two SAR bands, found {source.count}: {path}"
            )

        if (
            row1 < 0
            or col1 < 0
            or row2 > source.height
            or col2 > source.width
        ):
            raise ValueError(
                f"SAR crop outside image bounds: {path}"
            )

        window = Window(
            col1,
            row1,
            SAR_SIZE,
            SAR_SIZE,
        )

        sar = source.read(
            window=window,
            out_dtype="float32",
        )

    if sar.shape != (2, SAR_SIZE, SAR_SIZE):
        raise ValueError(
            f"Unexpected SAR crop shape: {sar.shape}"
        )

    return np.nan_to_num(
        sar,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )


# =========================================================
# MODEL-SPECIFIC SAR PREPROCESSING
# =========================================================

def normalize_sar_m3(sar):
    """
    M3: independent per-crop, per-channel z-score.
    Matches scripts/kd3_dataset.py.
    """

    normalized = np.zeros_like(
        sar,
        dtype=np.float32,
    )

    for channel in range(2):
        band = sar[channel]
        mean = band.mean()
        std = band.std()

        if std < 1e-6:
            normalized[channel] = band - mean
        else:
            normalized[channel] = (band - mean) / std

    return torch.from_numpy(
        normalized.copy()
    ).float()


def normalize_sar_m5(sar):
    """
    M5: shared KD3 training-split channel normalization.
    Matches scripts/kd3_dataset_shared.py.
    """

    normalized = (
        sar - SAR_MEAN[:, None, None]
    ) / SAR_STD[:, None, None]

    return torch.from_numpy(
        normalized.astype(np.float32, copy=False).copy()
    ).float()


def prepare_uploaded_sar(sar, model_id, name="SAR image"):
    """
    Validate and normalize an already extracted uploaded SAR crop.

    Expected input:
        Two bands, 32 x 32.

    The input must be raw SAR values, not previously normalized.
    """

    array = np.asarray(sar, dtype=np.float32)

    if array.shape != (2, SAR_SIZE, SAR_SIZE):
        raise ValueError(
            f"{name} must have shape (2, 32, 32); "
            f"received {array.shape}."
        )

    array = np.nan_to_num(
        array,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    if model_id == "M3":
        return normalize_sar_m3(array)

    if model_id == "M5":
        return normalize_sar_m5(array)

    raise ValueError(
        f"SAR input is not supported for model {model_id}."
    )


def load_sar_pair(row, model_id):
    pre_path = resolve_kd_path(row["sar_pre"])
    post_path = resolve_kd_path(row["sar_post"])

    pre_raw = load_raw_sar(
        pre_path,
        row["sar_pre_row"],
        row["sar_pre_col"],
    )

    post_raw = load_raw_sar(
        post_path,
        row["sar_post_row"],
        row["sar_post_col"],
    )

    if model_id == "M3":
        normalize = normalize_sar_m3
    elif model_id == "M5":
        normalize = normalize_sar_m5
    else:
        raise ValueError(
            f"SAR input is not supported for model {model_id}."
        )

    return normalize(pre_raw), normalize(post_raw)


# =========================================================
# MODEL LOADING
# =========================================================

def load_model(model_id):
    global _active_model_id
    global _active_model

    model_id = str(model_id).strip().upper()

    if model_id not in CHECKPOINTS:
        raise ValueError(
            "Invalid model ID. Choose M3, M4, or M5."
        )

    if _active_model_id == model_id and _active_model is not None:
        return _active_model

    # Release the previously loaded model.
    if _active_model is not None:
        del _active_model
        _active_model = None
        _active_model_id = None
        gc.collect()

        if DEVICE.type == "mps":
            torch.mps.empty_cache()

    checkpoint_path = CHECKPOINTS[model_id]

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    # -----------------------------------------------------
    # M3: MULTIMODAL TEACHER
    # -----------------------------------------------------

    if model_id == "M3":
        if checkpoint.get("architecture") != "M3_SwinLarge_VMambaSmall":
            raise ValueError("Unexpected M3 checkpoint architecture.")

        from models.m3_multimodal_teacher import build_m3_teacher

        model = build_m3_teacher(
            optical_pretrained=False,
            checkpoint_swin_stage2=True,
            loss_mode="baseline",
        )

    # -----------------------------------------------------
    # M4: OPTICAL STUDENT
    # -----------------------------------------------------

    elif model_id == "M4":
        if checkpoint.get("architecture") != "M4_OpticalSiameseSwin_KD":
            raise ValueError("Unexpected M4 checkpoint architecture.")

        if checkpoint.get("student_architecture") != "M1OpticalSiameseSwin":
            raise ValueError("Unexpected M4 student architecture.")

        from models.m1_optical import M1OpticalSiameseSwin

        model = M1OpticalSiameseSwin(
            num_classes=4,
            img_size=256,
        )

    # -----------------------------------------------------
    # M5: SAR STUDENT V3
    # -----------------------------------------------------

    else:
        if checkpoint.get("architecture") != "M5_SARSiameseVMamba_MultimodalKD":
            raise ValueError("Unexpected M5 checkpoint architecture.")

        from models.m2_sar import M2SARSiameseVMamba

        model = M2SARSiameseVMamba(
            num_classes=4,
        )

    state_dict = checkpoint.get("model_state_dict")

    if not isinstance(state_dict, dict):
        raise ValueError("Checkpoint has no valid model_state_dict.")

    model.load_state_dict(
        state_dict,
        strict=True,
    )

    model.to(DEVICE)
    model.eval()

    _active_model = model
    _active_model_id = model_id

    del checkpoint
    gc.collect()

    return _active_model


# =========================================================
# BUILD PAIRED-DATASET MODEL INPUTS
# =========================================================

def prepare_inputs(row, model_id):
    inputs = {}

    if model_id in ("M3", "M4"):
        sample_id = row["sample_id"]

        optical_pre = load_optical(sample_id, "pre")
        optical_post = load_optical(sample_id, "post")

        inputs["optical_pre"] = optical_pre.unsqueeze(0).to(DEVICE)
        inputs["optical_post"] = optical_post.unsqueeze(0).to(DEVICE)

    if model_id in ("M3", "M5"):
        sar_pre, sar_post = load_sar_pair(row, model_id)

        inputs["sar_pre"] = sar_pre.unsqueeze(0).to(DEVICE)
        inputs["sar_post"] = sar_post.unsqueeze(0).to(DEVICE)

    return inputs


# =========================================================
# BUILD UPLOADED-SCENE MODEL INPUTS
# =========================================================

def prepare_uploaded_inputs(
    model_id,
    optical_pre=None,
    optical_post=None,
    sar_pre=None,
    sar_post=None,
):
    """
    Prepare model inputs from crops extracted from uploaded scenes.

    Optical inputs:
        Raw RGB crops, HWC or CHW, 256 x 256.

    SAR inputs:
        Raw two-band crops, 2 x 32 x 32.

    No paired_metadata.csv lookup occurs here.
    """

    inputs = {}

    if model_id in ("M3", "M4"):
        if optical_pre is None or optical_post is None:
            raise ValueError(
                f"{model_id} requires both uploaded optical pre- and post-disaster crops."
            )

        pre_tensor = prepare_uploaded_optical(
            optical_pre,
            "optical pre-disaster crop",
        )

        post_tensor = prepare_uploaded_optical(
            optical_post,
            "optical post-disaster crop",
        )

        inputs["optical_pre"] = pre_tensor.unsqueeze(0).to(DEVICE)
        inputs["optical_post"] = post_tensor.unsqueeze(0).to(DEVICE)

    if model_id in ("M3", "M5"):
        if sar_pre is None or sar_post is None:
            raise ValueError(
                f"{model_id} requires both uploaded SAR pre- and post-disaster crops."
            )

        pre_tensor = prepare_uploaded_sar(
            sar_pre,
            model_id,
            "SAR pre-disaster crop",
        )

        post_tensor = prepare_uploaded_sar(
            sar_post,
            model_id,
            "SAR post-disaster crop",
        )

        inputs["sar_pre"] = pre_tensor.unsqueeze(0).to(DEVICE)
        inputs["sar_post"] = post_tensor.unsqueeze(0).to(DEVICE)

    return inputs


# =========================================================
# SHARED MODEL FORWARD PASS
# =========================================================

def run_model(model, inputs, model_id):
    with torch.inference_mode():

        if model_id == "M3":
            output = model(
                pre_optical=inputs["optical_pre"],
                post_optical=inputs["optical_post"],
                pre_sar=inputs["sar_pre"],
                post_sar=inputs["sar_post"],
            )

            logits = output["fused_logits"]

        elif model_id == "M4":
            output = model(
                inputs["optical_pre"],
                inputs["optical_post"],
            )

            logits = (
                output[0]
                if isinstance(output, (tuple, list))
                else output
            )

        else:
            logits = model(
                inputs["sar_pre"],
                inputs["sar_post"],
            )

        if logits.ndim != 2 or logits.shape != (1, 4):
            raise RuntimeError(
                f"Unexpected model output shape: {tuple(logits.shape)}"
            )

        probabilities = torch.softmax(
            logits.float(),
            dim=1,
        )[0]

    return probabilities.detach().cpu().tolist()


# =========================================================
# BUILD PREDICTION RESPONSE
# =========================================================

def build_prediction_response(
    building_uid,
    model_id,
    probabilities,
    sample_id=None,
    input_source="uploaded_scenes",
):
    predicted_index = int(np.argmax(probabilities))

    return {
        "building_uid": building_uid,
        "sample_id": sample_id,
        "model_id": model_id,
        "prediction": CLASS_NAMES[predicted_index],
        "class_index": predicted_index,
        "confidence": float(probabilities[predicted_index]),
        "probabilities": {
            class_name: float(probabilities[index])
            for index, class_name in enumerate(CLASS_NAMES)
        },
        "device": str(DEVICE),
        "input_source": input_source,
        "status": "Building damage prediction completed successfully",
    }


# =========================================================
# PAIRED-DATASET DAMAGE PREDICTION
# =========================================================

def predict_building(row, building_uid, model_id):
    """
    Existing inference path using paired_metadata.csv and local crops.
    Preserved for compatibility.
    """

    model_id = str(model_id).strip().upper()

    if model_id not in ("M3", "M4", "M5"):
        raise ValueError("Model ID must be M3, M4, or M5.")

    model = load_model(model_id)
    inputs = prepare_inputs(row, model_id)

    probabilities = run_model(
        model,
        inputs,
        model_id,
    )

    return build_prediction_response(
        building_uid=building_uid,
        model_id=model_id,
        probabilities=probabilities,
        sample_id=row.get("sample_id"),
        input_source="paired_dataset",
    )


# =========================================================
# UPLOADED-SCENE DAMAGE PREDICTION
# =========================================================

def predict_uploaded_building(
    building_uid,
    model_id,
    optical_pre=None,
    optical_post=None,
    sar_pre=None,
    sar_post=None,
):
    """
    Run inference directly on crops extracted from uploaded satellite scenes.

    This function does NOT:
    - Read paired_metadata.csv.
    - Look up local paired-crop files.
    - Use ground-truth damage labels.

    Required inputs:
        M3: optical pre/post and SAR pre/post.
        M4: optical pre/post.
        M5: SAR pre/post.
    """

    model_id = str(model_id).strip().upper()
    building_uid = str(building_uid).strip()

    if model_id not in ("M3", "M4", "M5"):
        raise ValueError("Model ID must be M3, M4, or M5.")

    if not building_uid:
        raise ValueError("A building UID is required.")

    model = load_model(model_id)

    inputs = prepare_uploaded_inputs(
        model_id=model_id,
        optical_pre=optical_pre,
        optical_post=optical_post,
        sar_pre=sar_pre,
        sar_post=sar_post,
    )

    probabilities = run_model(
        model,
        inputs,
        model_id,
    )

    return build_prediction_response(
        building_uid=building_uid,
        model_id=model_id,
        probabilities=probabilities,
        sample_id=None,
        input_source="uploaded_scenes",
    )
