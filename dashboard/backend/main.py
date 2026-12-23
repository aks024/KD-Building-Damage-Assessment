import os
import base64
import csv
import io
import json
import math
import uuid
import shutil
from pathlib import Path

import numpy as np
import rasterio
from rasterio.io import MemoryFile
from rasterio.windows import Window
from rasterio.warp import transform as transform_coordinates
from PIL import Image

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from shapely import from_wkt
from shapely.geometry import shape, mapping
from shapely.validation import explain_validity

# Corrected local import
from inference import (
    predict_building,
    predict_uploaded_building,
)


app = FastAPI(title="TerraVision API")


# =========================================================
# PATHS AND CONFIGURATION
# =========================================================

KD_ROOT = Path(os.environ.get("KD_DATA_ROOT", str(Path.home() / "Desktop" / "KD")))
DATASET_ROOT = KD_ROOT / "Dataset"

PROJECT_ROOT = Path(__file__).resolve().parents[2]

UPLOAD_DATASET_ROOT = PROJECT_ROOT / "dashboard_upload_dataset"
SCENE_MANIFEST = UPLOAD_DATASET_ROOT / "scene_manifest.csv"
BUILDING_ELIGIBILITY = UPLOAD_DATASET_ROOT / "building_eligibility.csv"

UPLOAD_ROOT = Path(__file__).resolve().parent / "uploads"
UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)

PAIRED_METADATA = DATASET_ROOT / "paired_crops" / "paired_metadata.csv"

OPTICAL_CROP_SIZE = 256
SAR_CROP_SIZE = 32

SAR_MEAN = np.array(
    [-8.266116, -14.919913],
    dtype=np.float32,
)

SAR_STD = np.array(
    [3.989205, 3.663499],
    dtype=np.float32,
)

SUPPORTED_MODELS = ("M3", "M4", "M5")


# =========================================================
# REQUEST MODELS
# =========================================================

class BuildingCropRequest(BaseModel):
    building_uid: str


class BuildingPredictionRequest(BaseModel):
    building_uid: str
    model_id: str


class UploadedBuildingRequest(BaseModel):
    session_id: str
    building_uid: str
    model_id: str


# =========================================================
# CORS
# =========================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================================================
# GENERAL UTILITIES
# =========================================================

def safe_float(value):
    if value is None:
        return None

    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def validate_model_id(model_id):
    model_id = str(model_id).strip().upper()

    if model_id not in SUPPORTED_MODELS:
        raise HTTPException(
            status_code=400,
            detail="Invalid model ID. Choose M3, M4, or M5.",
        )

    return model_id


def validate_building_geometry(geometry, index):
    if geometry.geom_type not in ("Polygon", "MultiPolygon"):
        raise HTTPException(
            status_code=400,
            detail=f"Building {index} must be a Polygon or MultiPolygon.",
        )

    if geometry.is_empty:
        raise HTTPException(
            status_code=400,
            detail=f"Building {index} has empty geometry.",
        )

    if not geometry.is_valid:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Building {index} has invalid geometry: "
                f"{explain_validity(geometry)}"
            ),
        )

    west, south, east, north = geometry.bounds

    if (
        west < -180
        or east > 180
        or south < -90
        or north > 90
    ):
        raise HTTPException(
            status_code=400,
            detail=f"Building {index} has coordinates outside WGS84 limits.",
        )

    return geometry


def build_feature_response(geometry, properties, fallback_id):
    bounds = geometry.bounds

    return {
        "feature_id": str(properties.get("uid") or fallback_id),
        "geometry_type": geometry.geom_type,
        "building_uid": properties.get("uid"),
        "geometry": mapping(geometry),
        "bounds": {
            "west": safe_float(bounds[0]),
            "south": safe_float(bounds[1]),
            "east": safe_float(bounds[2]),
            "north": safe_float(bounds[3]),
        },
        "centroid": {
            "longitude": safe_float(geometry.centroid.x),
            "latitude": safe_float(geometry.centroid.y),
        },
    }


def encode_png(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode("ascii")

    return f"data:image/png;base64,{encoded}"


# =========================================================
# EXISTING PAIRED-DATASET UTILITIES
# =========================================================

def resolve_dataset_path(relative_path):
    path = Path(relative_path)

    if not path.is_absolute():
        path = KD_ROOT / path

    path = path.resolve()
    root = KD_ROOT.resolve()

    try:
        path.relative_to(root)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="A metadata path points outside the KD project directory.",
        )

    if not path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Dataset source file not found: {path.name}",
        )

    return path


def load_metadata_row(building_uid):
    if not PAIRED_METADATA.is_file():
        raise HTTPException(
            status_code=500,
            detail=f"Paired metadata file not found: {PAIRED_METADATA}",
        )

    matches = []

    with PAIRED_METADATA.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as csv_file:

        reader = csv.DictReader(csv_file)

        for row in reader:
            if row.get("building_uid") == building_uid:
                matches.append(row)

                if len(matches) > 1:
                    break

    if not matches:
        raise HTTPException(
            status_code=404,
            detail="No paired dataset record was found for this building UID.",
        )

    if len(matches) != 1:
        raise HTTPException(
            status_code=409,
            detail="Multiple paired dataset records match this building UID.",
        )

    return matches[0]


def extract_optical_crop(path, center_x, center_y):
    center_x = int(round(float(center_x)))
    center_y = int(round(float(center_y)))

    half = OPTICAL_CROP_SIZE // 2

    left = center_x - half
    top = center_y - half
    right = left + OPTICAL_CROP_SIZE
    bottom = top + OPTICAL_CROP_SIZE

    with Image.open(path) as source:
        image = source.convert("RGB")

        if (
            left < 0
            or top < 0
            or right > image.width
            or bottom > image.height
        ):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Optical crop outside image bounds. "
                    f"Image size: {image.width}x{image.height}; "
                    f"crop centre: ({center_x}, {center_y})."
                ),
            )

        crop = image.crop((left, top, right, bottom))

    return {
        "image": crop,
        "center": {
            "x": center_x,
            "y": center_y,
        },
        "origin": {
            "x": left,
            "y": top,
        },
    }


def extract_sar_crop(path, center_row, center_col):
    row = int(round(float(center_row)))
    col = int(round(float(center_col)))

    half = SAR_CROP_SIZE // 2

    row1 = row - half
    col1 = col - half
    row2 = row1 + SAR_CROP_SIZE
    col2 = col1 + SAR_CROP_SIZE

    with rasterio.open(path) as source:

        if source.count != 2:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Expected two SAR bands in {path.name}; "
                    f"found {source.count}."
                ),
            )

        if (
            row1 < 0
            or col1 < 0
            or row2 > source.height
            or col2 > source.width
        ):
            raise HTTPException(
                status_code=400,
                detail=(
    f"The SAR crop extends beyond the source image. "
    f"Raster dimensions: {source.width}x{source.height}; "
    f"crop centre (row, col): ({row}, {col}); "
    f"crop bounds: rows {row1}:{row2}, cols {col1}:{col2}; "
    f"crop size: {SAR_CROP_SIZE}."
),
            )

        window = Window(
            col1,
            row1,
            SAR_CROP_SIZE,
            SAR_CROP_SIZE,
        )

        sar = source.read(
            window=window,
            out_dtype="float32",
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

    normalized = normalized.astype(np.float32, copy=False)

    preview = make_sar_preview(normalized)

    return {
        "preview": preview,
        "normalized": normalized,
        "center": {
            "row": row,
            "col": col,
        },
        "window": {
            "row_start": row1,
            "row_end": row2,
            "col_start": col1,
            "col_end": col2,
        },
    }


# =========================================================
# UPLOADED SCENE: FILE VALIDATION
# =========================================================

async def read_upload(file, allowed_extensions, label):
    if file is None:
        return None

    filename = file.filename or ""
    extension = Path(filename).suffix.lower()

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=(
                f"{label} has an unsupported file extension. "
                f"Accepted: {', '.join(allowed_extensions)}."
            ),
        )

    contents = await file.read()

    if not contents:
        raise HTTPException(
            status_code=400,
            detail=f"{label} is empty.",
        )

    return contents

def validate_optical_file(path, label):
    try:
        with Image.open(path) as image:
            image.verify()

        with Image.open(path) as image:
            if image.size != (1024, 1024):
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"{label} must be 1024x1024 pixels. "
                        f"Received {image.width}x{image.height}."
                    ),
                )

            if image.mode not in ("RGB", "RGBA", "L", "P"):
                raise HTTPException(
                    status_code=400,
                    detail=f"{label} has an unsupported image mode.",
                )

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=f"Could not read {label}: {error}",
        )
def validate_sar_file(path, label):
    try:
        with rasterio.open(path) as source:

            if source.count != 2:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"{label} must contain exactly two SAR bands; "
                        f"found {source.count}."
                    ),
                )

            if source.crs is None:
                raise HTTPException(
                    status_code=400,
                    detail=f"{label} has no coordinate reference system.",
                )

            if source.width < SAR_CROP_SIZE:
                raise HTTPException(
                    status_code=400,
                    detail=f"{label} is narrower than 32 pixels.",
                )

            if source.height < SAR_CROP_SIZE:
                raise HTTPException(
                    status_code=400,
                    detail=f"{label} is shorter than 32 pixels.",
                )

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=f"Could not read {label}: {error}",
        )


# =========================================================
# UPLOADED SCENE: xBD FOOTPRINT PARSING
# =========================================================

def parse_xbd_buildings(data):
    raw_features = data.get("features")

    if not isinstance(raw_features, dict):
        raise HTTPException(
            status_code=400,
            detail=(
                "Uploaded footprint file must be an xBD JSON "
                "containing features.lng_lat and features.xy."
            ),
        )

    lng_lat_features = raw_features.get("lng_lat")
    xy_features = raw_features.get("xy")

    if not isinstance(lng_lat_features, list):
        raise HTTPException(
            status_code=400,
            detail="xBD features.lng_lat must be a list.",
        )

    if not isinstance(xy_features, list):
        raise HTTPException(
            status_code=400,
            detail="xBD features.xy must be a list.",
        )

    xy_by_uid = {}

    for feature in xy_features:
        if not isinstance(feature, dict):
            continue

        properties = feature.get("properties") or {}
        uid = properties.get("uid")

        if uid is None:
            continue

        uid = str(uid)

        if uid in xy_by_uid:
            raise HTTPException(
                status_code=400,
                detail=f"Duplicate xBD pixel-geometry UID: {uid}",
            )

        xy_by_uid[uid] = feature

    buildings = {}
    response_features = []
    all_bounds = []

    for index, feature in enumerate(lng_lat_features):

        if not isinstance(feature, dict):
            continue

        properties = feature.get("properties") or {}

        if not isinstance(properties, dict):
            continue

        if properties.get("feature_type") != "building":
            continue

        uid = properties.get("uid")

        if uid is None:
            raise HTTPException(
                status_code=400,
                detail=f"xBD building {index + 1} has no UID.",
            )

        uid = str(uid)

        if uid in buildings:
            raise HTTPException(
                status_code=400,
                detail=f"Duplicate xBD building UID: {uid}",
            )

        geographic_wkt = feature.get("wkt")

        if not isinstance(geographic_wkt, str):
            raise HTTPException(
                status_code=400,
                detail=f"xBD building {uid} has no geographic WKT.",
            )

        try:
            geographic_geometry = from_wkt(geographic_wkt)
        except Exception:
            raise HTTPException(
                status_code=400,
                detail=f"Could not parse geographic geometry for {uid}.",
            )

        geographic_geometry = validate_building_geometry(
            geographic_geometry,
            index + 1,
        )

        xy_feature = xy_by_uid.get(uid)

        if xy_feature is None:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"No matching xBD pixel geometry was found "
                    f"for building UID {uid}."
                ),
            )

        xy_wkt = xy_feature.get("wkt")

        if not isinstance(xy_wkt, str):
            raise HTTPException(
                status_code=400,
                detail=f"xBD building {uid} has no pixel-coordinate WKT.",
            )

        try:
            pixel_geometry = from_wkt(xy_wkt)
        except Exception:
            raise HTTPException(
                status_code=400,
                detail=f"Could not parse pixel geometry for {uid}.",
            )

        if (
            pixel_geometry.is_empty
            or pixel_geometry.geom_type not in ("Polygon", "MultiPolygon")
            or not pixel_geometry.is_valid
        ):
            raise HTTPException(
                status_code=400,
                detail=f"xBD building {uid} has invalid pixel geometry.",
            )

        pixel_centroid = pixel_geometry.centroid

        center_x = safe_float(pixel_centroid.x)
        center_y = safe_float(pixel_centroid.y)

        if center_x is None or center_y is None:
            raise HTTPException(
                status_code=400,
                detail=f"xBD building {uid} has invalid pixel coordinates.",
            )

        response_feature = build_feature_response(
            geographic_geometry,
            properties,
            f"building_{index + 1}",
        )

        buildings[uid] = {
            "optical_center_x": center_x,
            "optical_center_y": center_y,
            "longitude": safe_float(geographic_geometry.centroid.x),
            "latitude": safe_float(geographic_geometry.centroid.y),
        }

        response_features.append(response_feature)
        all_bounds.append(geographic_geometry.bounds)

    if not buildings:
        raise HTTPException(
            status_code=400,
            detail="No valid xBD building footprints were found.",
        )

    overall_bounds = {
        "west": safe_float(min(item[0] for item in all_bounds)),
        "south": safe_float(min(item[1] for item in all_bounds)),
        "east": safe_float(max(item[2] for item in all_bounds)),
        "north": safe_float(max(item[3] for item in all_bounds)),
    }

    return {
        "buildings": buildings,
        "features": response_features,
        "overall_bounds": overall_bounds,
    }


# =========================================================
# UPLOADED SCENE: SESSION MANAGEMENT
# =========================================================

def load_upload_session(session_id):
    try:
        parsed_id = uuid.UUID(str(session_id))
    except (ValueError, TypeError):
        raise HTTPException(
            status_code=400,
            detail="Invalid upload session ID.",
        )

    session_dir = UPLOAD_ROOT / str(parsed_id)
    metadata_path = session_dir / "session.json"

    if not metadata_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=(
                "Upload session was not found. "
                "Please upload the satellite scenes again."
            ),
        )

    try:
        with metadata_path.open("r", encoding="utf-8") as file:
            session = json.load(file)
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Could not read upload session metadata.",
        )

    session["session_dir"] = str(session_dir)

    return session


def session_file(session, key):
    filename = session.get("files", {}).get(key)

    if not filename:
        raise HTTPException(
            status_code=400,
            detail=f"The upload session has no {key} file.",
        )

    path = (Path(session["session_dir"]) / filename).resolve()
    session_root = Path(session["session_dir"]).resolve()

    try:
        path.relative_to(session_root)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid upload session file path.",
        )

    if not path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Uploaded file {key} is no longer available.",
        )

    return path


def validate_session_model(session, model_id):
    model_id = validate_model_id(model_id)

    if session.get("model_id") != model_id:
        raise HTTPException(
            status_code=400,
            detail=(
                f"This upload session was created for "
                f"{session.get('model_id')}, not {model_id}."
            ),
        )

    return model_id


# =========================================================
# UPLOADED SCENE: OPTICAL EXTRACTION
# =========================================================

def extract_uploaded_optical(session, building_uid, timepoint):
    if timepoint not in ("pre", "post"):
        raise ValueError("Invalid optical timepoint.")

    building = session.get("buildings", {}).get(building_uid)

    if building is None:
        raise HTTPException(
            status_code=404,
            detail="Building UID was not found in this upload session.",
        )

    key = f"optical_{timepoint}"
    path = session_file(session, key)

    return extract_optical_crop(
        path,
        building["optical_center_x"],
        building["optical_center_y"],
    )


# =========================================================
# UPLOADED SCENE: SAR EXTRACTION
# =========================================================

def read_raw_uploaded_sar(path, center_row, center_col):
    row = int(round(float(center_row)))
    col = int(round(float(center_col)))

    half = SAR_CROP_SIZE // 2

    window = Window(
        col - half,
        row - half,
        SAR_CROP_SIZE,
        SAR_CROP_SIZE,
    )

    with rasterio.open(path) as source:
        raw = source.read(
            window=window,
            out_dtype="float32",
        )

    return np.nan_to_num(
        raw,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )


def get_raster_crs(path):
    with rasterio.open(path) as source:
        return str(source.crs)


def make_sar_preview(normalized):
    clipped = np.clip(normalized, -3.0, 3.0)

    display = (
        (clipped + 3.0) / 6.0 * 255.0
    ).astype(np.uint8)

    preview_array = np.stack(
        [
            display[0],
            display[1],
            (
                (
                    display[0].astype(np.uint16)
                    + display[1].astype(np.uint16)
                ) // 2
            ).astype(np.uint8),
        ],
        axis=-1,
    )

    return Image.fromarray(preview_array, mode="RGB")


def extract_uploaded_sar(session, building_uid, timepoint, model_id):
    if timepoint not in ("pre", "post"):
        raise ValueError("Invalid SAR timepoint.")

    building = session.get("buildings", {}).get(building_uid)

    if building is None:
        raise HTTPException(
            status_code=404,
            detail="Building UID was not found in this upload session.",
        )

    key = f"sar_{timepoint}"
    path = session_file(session, key)

    longitude = float(building["longitude"])
    latitude = float(building["latitude"])

    try:
        with rasterio.open(path) as source:

            if source.crs is None:
                raise HTTPException(
                    status_code=400,
                    detail=f"{key} GeoTIFF has no CRS.",
                )

            transformed_x, transformed_y = transform_coordinates(
                "EPSG:4326",
                source.crs,
                [longitude],
                [latitude],
            )

            center_row, center_col = source.index(
                transformed_x[0],
                transformed_y[0],
            )

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Could not transform building coordinates into "
                f"{key} GeoTIFF coordinates: {error}"
            ),
        )

    crop = extract_sar_crop(path, center_row, center_col)

    raw = read_raw_uploaded_sar(
        path,
        crop["center"]["row"],
        crop["center"]["col"],
    )

    if model_id == "M3":
        normalized = np.zeros_like(raw, dtype=np.float32)

        for channel in range(2):
            band = raw[channel]
            mean = band.mean()
            std = band.std()

            if std < 1e-6:
                normalized[channel] = band - mean
            else:
                normalized[channel] = (band - mean) / std

        preview = make_sar_preview(normalized)
        normalization = "Per-crop channel z-score"

    else:
        preview = make_sar_preview(crop["normalized"])
        normalization = "Shared KD3 training-split mean and standard deviation"

    return {
        "raw": raw,
        "preview": preview,
        "center": crop["center"],
        "window": crop["window"],
        "crs": get_raster_crs(path),
        "normalization": normalization,
    }


# =========================================================
# UPLOADED SCENE: EXTRACT MODEL INPUTS
# =========================================================

def extract_uploaded_inputs(session, building_uid, model_id):
    inputs = {
        "optical_pre": None,
        "optical_post": None,
        "sar_pre": None,
        "sar_post": None,
    }

    if model_id in ("M3", "M4"):
        inputs["optical_pre"] = extract_uploaded_optical(
            session, building_uid, "pre"
        )

        inputs["optical_post"] = extract_uploaded_optical(
            session, building_uid, "post"
        )

    if model_id in ("M3", "M5"):
        inputs["sar_pre"] = extract_uploaded_sar(
            session, building_uid, "pre", model_id
        )

        inputs["sar_post"] = extract_uploaded_sar(
            session, building_uid, "post", model_id
        )

    return inputs


# =========================================================
# HOME
# =========================================================

@app.get("/")
def home():
    return {
        "message": "TerraVision API is running",
        "uploaded_scene_inference": True,
        "supported_models": list(SUPPORTED_MODELS),
    }


# =========================================================
# GEOTIFF INSPECTION
# =========================================================

@app.post("/inspect-geotiff")
async def inspect_geotiff(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith((".tif", ".tiff")):
        raise HTTPException(
            status_code=400,
            detail="Please upload a GeoTIFF (.tif or .tiff) file.",
        )

    try:
        contents = await file.read()

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is empty.",
            )

        with MemoryFile(contents) as memory_file:
            with memory_file.open() as dataset:
                bounds = dataset.bounds

                return {
                    "filename": file.filename,
                    "width": dataset.width,
                    "height": dataset.height,
                    "bands": dataset.count,
                    "crs": str(dataset.crs) if dataset.crs else None,
                    "bounds": {
                        "left": safe_float(bounds.left),
                        "bottom": safe_float(bounds.bottom),
                        "right": safe_float(bounds.right),
                        "top": safe_float(bounds.top),
                    },
                    "resolution": [
                        safe_float(value) for value in dataset.res
                    ],
                    "data_types": list(dataset.dtypes),
                    "nodata": safe_float(dataset.nodata),
                    "status": "GeoTIFF inspected successfully",
                }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=f"Could not read GeoTIFF: {str(error)}",
        )

    finally:
        await file.close()


# =========================================================
# GEOJSON AND xBD FOOTPRINT INSPECTION
# =========================================================

@app.post("/inspect-geojson")
async def inspect_geojson(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith((".geojson", ".json")):
        raise HTTPException(
            status_code=400,
            detail="Please upload a GeoJSON (.geojson) or xBD (.json) file.",
        )

    try:
        contents = await file.read()

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is empty.",
            )

        try:
            data = json.loads(contents)
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is not valid JSON.",
            )

        if not isinstance(data, dict):
            raise HTTPException(
                status_code=400,
                detail="Expected a JSON object.",
            )

        inspected_features = []
        all_bounds = []

        raw_features = data.get("features")

        if isinstance(raw_features, dict) and isinstance(
            raw_features.get("lng_lat"), list
        ):
            source_format = "xBD"

            for index, feature in enumerate(raw_features["lng_lat"]):
                if not isinstance(feature, dict):
                    continue

                properties = feature.get("properties") or {}

                if properties.get("feature_type") != "building":
                    continue

                try:
                    geometry = from_wkt(feature.get("wkt", ""))
                except Exception:
                    raise HTTPException(
                        status_code=400,
                        detail=f"xBD building {index + 1} has unreadable WKT.",
                    )

                geometry = validate_building_geometry(
                    geometry, index + 1
                )

                response = build_feature_response(
                    geometry,
                    properties,
                    f"building_{index + 1}",
                )

                inspected_features.append(response)
                all_bounds.append(geometry.bounds)

        else:
            source_format = "GeoJSON"
            geojson_type = data.get("type")

            if geojson_type == "FeatureCollection":
                features = data.get("features")

                if not isinstance(features, list) or not features:
                    raise HTTPException(
                        status_code=400,
                        detail="The FeatureCollection contains no features.",
                    )

            elif geojson_type == "Feature":
                features = [data]

            elif geojson_type in ("Polygon", "MultiPolygon"):
                features = [{
                    "type": "Feature",
                    "geometry": data,
                    "properties": {},
                }]

            else:
                raise HTTPException(
                    status_code=400,
                    detail="Expected a standard GeoJSON object or xBD annotations.",
                )

            for index, feature in enumerate(features):
                if not isinstance(feature, dict):
                    continue

                geometry_data = feature.get("geometry")

                if not isinstance(geometry_data, dict):
                    continue

                try:
                    geometry = shape(geometry_data)
                except Exception:
                    raise HTTPException(
                        status_code=400,
                        detail=f"GeoJSON feature {index + 1} has unreadable geometry.",
                    )

                geometry = validate_building_geometry(
                    geometry, index + 1
                )

                properties = feature.get("properties") or {}

                response = build_feature_response(
                    geometry,
                    properties,
                    feature.get("id") or f"building_{index + 1}",
                )

                inspected_features.append(response)
                all_bounds.append(geometry.bounds)

        if not inspected_features:
            raise HTTPException(
                status_code=400,
                detail="No building footprints were found.",
            )

        overall_bounds = {
            "west": safe_float(min(item[0] for item in all_bounds)),
            "south": safe_float(min(item[1] for item in all_bounds)),
            "east": safe_float(max(item[2] for item in all_bounds)),
            "north": safe_float(max(item[3] for item in all_bounds)),
        }

        return {
            "filename": file.filename,
            "source_format": source_format,
            "coordinate_reference": "WGS84 (longitude, latitude)",
            "building_count": len(inspected_features),
            "geometry_types": sorted({
                feature["geometry_type"]
                for feature in inspected_features
            }),
            "geographic_bounds": overall_bounds,
            "features": inspected_features,
            "status": "Building footprints inspected successfully",
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=f"Could not inspect building footprints: {str(error)}",
        )

    finally:
        await file.close()


# =========================================================
# CREATE AN UPLOADED-SCENE SESSION
# =========================================================

@app.post("/upload-scenes")
async def upload_scenes(
    model_id: str = Form(...),
    footprint_file: UploadFile = File(...),
    optical_pre: UploadFile = File(None),
    optical_post: UploadFile = File(None),
    sar_pre: UploadFile = File(None),
    sar_post: UploadFile = File(None),
):
    print("UPLOAD-SCENES: Request received")
    model_id = validate_model_id(model_id)

    session_id = str(uuid.uuid4())
    session_dir = UPLOAD_ROOT / session_id
    session_dir.mkdir(parents=True, exist_ok=False)

    try:
        required = {
            "M3": ("optical_pre", "optical_post", "sar_pre", "sar_post"),
            "M4": ("optical_pre", "optical_post"),
            "M5": ("sar_pre", "sar_post"),
        }[model_id]

        provided_uploads = {
            "optical_pre": optical_pre,
            "optical_post": optical_post,
            "sar_pre": sar_pre,
            "sar_post": sar_post,
        }

        for key in required:
            if provided_uploads[key] is None:
                raise HTTPException(
                    status_code=400,
                    detail=f"{model_id} requires the {key} upload.",
                )

        footprint_contents = await read_upload(
            footprint_file,
            (".json",),
            "xBD footprint JSON",
        )

        satellite_contents = {}

        for key in required:
            allowed = (
                (".png", ".jpg", ".jpeg")
                if key.startswith("optical")
                else (".tif", ".tiff")
            )

            satellite_contents[key] = await read_upload(
                provided_uploads[key],
                allowed,
                key,
            )

        try:
            footprint_data = json.loads(footprint_contents)
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise HTTPException(
                status_code=400,
                detail="The uploaded footprint file is not valid JSON.",
            )

        if not isinstance(footprint_data, dict):
            raise HTTPException(
                status_code=400,
                detail="The uploaded footprint file must be a JSON object.",
            )

        parsed = parse_xbd_buildings(footprint_data)

        saved_files = {}

        for key, contents in satellite_contents.items():
            extension = Path(
                provided_uploads[key].filename or ""
            ).suffix.lower()

            filename = f"{key}{extension}"
            destination = session_dir / filename
            destination.write_bytes(contents)

            saved_files[key] = filename

        footprint_path = session_dir / "footprints.json"
        footprint_path.write_bytes(footprint_contents)
        saved_files["footprint_file"] = "footprints.json"

        for key in required:
            path = session_dir / saved_files[key]

            if key.startswith("optical"):
                validate_optical_file(path, key)
            else:
                validate_sar_file(path, key)

        if model_id in ("M3", "M4"):
            with Image.open(
                session_dir / saved_files["optical_pre"]
            ) as pre_image:
                pre_size = pre_image.size

            with Image.open(
                session_dir / saved_files["optical_post"]
            ) as post_image:
                post_size = post_image.size

            if pre_size != post_size:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Optical pre- and post-disaster images must have "
                        "matching dimensions. "
                        f"Received {pre_size} and {post_size}."
                    ),
                )

        session_metadata = {
            "session_id": session_id,
            "model_id": model_id,
            "files": saved_files,
            "buildings": parsed["buildings"],
            "building_count": len(parsed["buildings"]),
        }

        with (session_dir / "session.json").open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(session_metadata, file)

        return {
            "session_id": session_id,
            "model_id": model_id,
            "filename": footprint_file.filename,
            "source_format": "xBD",
            "coordinate_reference": "WGS84 (longitude, latitude)",
            "building_count": len(parsed["features"]),
            "geometry_types": sorted({
                feature["geometry_type"]
                for feature in parsed["features"]
            }),
            "geographic_bounds": parsed["overall_bounds"],
            "features": parsed["features"],
            "uploaded_modalities": list(required),
            "status": (
                "Satellite scenes and xBD footprints uploaded "
                "and retained successfully"
            ),
        }

    except HTTPException:
        shutil.rmtree(session_dir, ignore_errors=True)
        raise

    except Exception as error:
        shutil.rmtree(session_dir, ignore_errors=True)

        raise HTTPException(
            status_code=400,
            detail=f"Could not create uploaded-scene session: {error}",
        )

    finally:
        for upload in (
            footprint_file,
            optical_pre,
            optical_post,
            sar_pre,
            sar_post,
        ):
            if upload is not None:
                await upload.close()



# =========================================================
# PREPARED DATASET: SCENE SELECTION AND SESSION CREATION
# =========================================================

DATASET_EVENT_LABELS = {
    "guatemala-volcano": "Guatemala Volcano",
    "hurricane-florence": "Hurricane Florence",
    "mexico-earthquake": "Mexico Earthquake",
    "portugal-wildfire": "Portugal Wildfire",
}


def resolve_upload_dataset_file(relative_path):
    root = UPLOAD_DATASET_ROOT.resolve()
    path = (root / relative_path).resolve()

    try:
        path.relative_to(root)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid prepared-dataset file path.",
        )

    if not path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Prepared-dataset file not found: {path.name}",
        )

    return path


def read_dataset_manifest():
    if not SCENE_MANIFEST.is_file():
        raise HTTPException(
            status_code=500,
            detail="Prepared-dataset scene manifest was not found.",
        )

    with SCENE_MANIFEST.open(
        "r", newline="", encoding="utf-8"
    ) as file:
        return list(csv.DictReader(file))


def read_building_eligibility(disaster, unit_id, model_id):
    if not BUILDING_ELIGIBILITY.is_file():
        raise HTTPException(
            status_code=500,
            detail="Prepared-dataset eligibility file was not found.",
        )

    eligibility_column = f"{model_id}_eligible"
    eligibility = {}

    with BUILDING_ELIGIBILITY.open(
        "r", newline="", encoding="utf-8"
    ) as file:
        for row in csv.DictReader(file):
            if (
                row.get("disaster") == disaster
                and row.get("unit_id") == unit_id
            ):
                uid = str(row.get("building_uid", ""))
                if uid:
                    eligibility[uid] = (
                        str(row.get(eligibility_column, "")).lower()
                        == "true"
                    )

    if not eligibility:
        raise HTTPException(
            status_code=404,
            detail="No building eligibility records were found for this scene.",
        )

    return eligibility


@app.get("/dataset-events")
def get_dataset_events():
    rows = read_dataset_manifest()
    grouped = {}

    for row in rows:
        disaster = row.get("disaster")
        if disaster not in DATASET_EVENT_LABELS:
            continue

        entry = grouped.setdefault(
            disaster,
            {"scene_count": 0, "building_count": 0},
        )
        entry["scene_count"] += 1
        entry["building_count"] += int(row.get("building_count", 0))

    return {
        "events": [
            {
                "disaster": disaster,
                "label": DATASET_EVENT_LABELS[disaster],
                **grouped[disaster],
            }
            for disaster in DATASET_EVENT_LABELS
            if disaster in grouped
        ]
    }


@app.get("/dataset-scenes/{disaster}")
def get_dataset_scenes(disaster: str):
    if disaster not in DATASET_EVENT_LABELS:
        raise HTTPException(
            status_code=400,
            detail="Unknown disaster event.",
        )

    rows = read_dataset_manifest()
    scenes = [
        {
            "unit_id": row["unit_id"],
            "building_count": int(row["building_count"]),
        }
        for row in rows
        if row.get("disaster") == disaster
    ]

    return {
        "disaster": disaster,
        "label": DATASET_EVENT_LABELS[disaster],
        "scenes": scenes,
    }


@app.post("/load-dataset-scene")
def load_dataset_scene(
    model_id: str = Form(...),
    disaster: str = Form(...),
    unit_id: str = Form(...),
):
    model_id = validate_model_id(model_id)

    if disaster not in DATASET_EVENT_LABELS:
        raise HTTPException(
            status_code=400,
            detail="Unknown disaster event.",
        )

    rows = read_dataset_manifest()
    matches = [
        row for row in rows
        if row.get("disaster") == disaster
        and row.get("unit_id") == unit_id
    ]

    if len(matches) != 1:
        raise HTTPException(
            status_code=404,
            detail="The selected scene was not found in the manifest.",
        )

    scene = matches[0]

    required = {
        "M3": ("optical_pre", "optical_post", "sar_pre", "sar_post"),
        "M4": ("optical_pre", "optical_post"),
        "M5": ("sar_pre", "sar_post"),
    }[model_id]

    eligibility = read_building_eligibility(
        disaster, unit_id, model_id
    )

    session_id = str(uuid.uuid4())
    session_dir = UPLOAD_ROOT / session_id
    session_dir.mkdir(parents=True, exist_ok=False)

    try:
        footprint_path = resolve_upload_dataset_file(
            scene["label_post"]
        )
        footprint_contents = footprint_path.read_bytes()

        try:
            footprint_data = json.loads(footprint_contents)
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise HTTPException(
                status_code=400,
                detail="The prepared footprint file is not valid JSON.",
            )

        parsed = parse_xbd_buildings(footprint_data)

        missing_footprints = set(eligibility) - set(parsed["buildings"])

        if missing_footprints:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Some eligible building UIDs are missing from the "
                    "scene footprints."
                ),
            )

        eligible_uids = {
            uid for uid, is_eligible in eligibility.items()
            if is_eligible
        }

        parsed["buildings"] = {
            uid: building
            for uid, building in parsed["buildings"].items()
            if uid in eligible_uids
        }
        parsed["features"] = [
            feature for feature in parsed["features"]
            if str(feature.get("building_uid")) in eligible_uids
        ]

        if not parsed["buildings"]:
            raise HTTPException(
                status_code=400,
                detail=f"No buildings are eligible for {model_id} in this scene.",
            )

        saved_files = {}
        extensions = {
            "optical_pre": ".png",
            "optical_post": ".png",
            "sar_pre": ".tif",
            "sar_post": ".tif",
        }

        for key in required:
            source_path = resolve_upload_dataset_file(scene[key])
            filename = f"{key}{extensions[key]}"
            destination = session_dir / filename
            shutil.copy2(source_path, destination)
            saved_files[key] = filename

            if key.startswith("optical"):
                validate_optical_file(destination, key)
            else:
                validate_sar_file(destination, key)

        if model_id in ("M3", "M4"):
            with Image.open(session_dir / saved_files["optical_pre"]) as pre:
                pre_size = pre.size
            with Image.open(session_dir / saved_files["optical_post"]) as post:
                post_size = post.size

            if pre_size != post_size:
                raise HTTPException(
                    status_code=400,
                    detail="Optical pre- and post-disaster dimensions do not match.",
                )

        shutil.copy2(
            footprint_path,
            session_dir / "footprints.json",
        )
        saved_files["footprint_file"] = "footprints.json"

        session_metadata = {
            "session_id": session_id,
            "model_id": model_id,
            "files": saved_files,
            "buildings": parsed["buildings"],
            "building_count": len(parsed["buildings"]),
            "dataset": {
                "disaster": disaster,
                "unit_id": unit_id,
            },
        }

        with (session_dir / "session.json").open(
            "w", encoding="utf-8"
        ) as file:
            json.dump(session_metadata, file)

        return {
            "session_id": session_id,
            "model_id": model_id,
            "filename": "footprints.json",
            "source_format": "xBD",
            "coordinate_reference": "WGS84 (longitude, latitude)",
            "building_count": len(parsed["features"]),
            "geometry_types": sorted({
                feature["geometry_type"]
                for feature in parsed["features"]
            }),
            "geographic_bounds": parsed["overall_bounds"],
            "features": parsed["features"],
            "uploaded_modalities": list(required),
            "dataset": {
                "disaster": disaster,
                "disaster_label": DATASET_EVENT_LABELS[disaster],
                "unit_id": unit_id,
            },
            "status": (
                "Prepared disaster scene loaded and validated successfully"
            ),
        }

    except HTTPException:
        shutil.rmtree(session_dir, ignore_errors=True)
        raise

    except Exception as error:
        shutil.rmtree(session_dir, ignore_errors=True)
        raise HTTPException(
            status_code=400,
            detail=f"Could not load prepared dataset scene: {error}",
        )


# =========================================================
# EXTRACT CROPS FROM UPLOADED SCENES
# =========================================================

@app.post("/extract-uploaded-building-crops")
def extract_uploaded_building_crops(
    request: UploadedBuildingRequest,
):
    session = load_upload_session(request.session_id)

    model_id = validate_session_model(
        session,
        request.model_id,
    )

    building_uid = request.building_uid.strip()

    if not building_uid:
        raise HTTPException(
            status_code=400,
            detail="A building UID is required.",
        )

    if building_uid not in session["buildings"]:
        raise HTTPException(
            status_code=404,
            detail="Building UID was not found in this upload session.",
        )

    inputs = extract_uploaded_inputs(
        session,
        building_uid,
        model_id,
    )

    response = {
        "building_uid": building_uid,
        "session_id": request.session_id,
        "model_id": model_id,
        "input_source": "uploaded_scenes",
        "crop_sizes": {
            "optical": OPTICAL_CROP_SIZE,
            "sar": SAR_CROP_SIZE,
        },
    }

    if model_id in ("M3", "M4"):
        response["optical"] = {
            "pre": {
                "preview": encode_png(inputs["optical_pre"]["image"]),
                "width": OPTICAL_CROP_SIZE,
                "height": OPTICAL_CROP_SIZE,
                "center": inputs["optical_pre"]["center"],
                "origin": inputs["optical_pre"]["origin"],
                "preprocessing": "RGB, float32, divided by 255",
            },
            "post": {
                "preview": encode_png(inputs["optical_post"]["image"]),
                "width": OPTICAL_CROP_SIZE,
                "height": OPTICAL_CROP_SIZE,
                "center": inputs["optical_post"]["center"],
                "origin": inputs["optical_post"]["origin"],
                "preprocessing": "RGB, float32, divided by 255",
            },
        }

    if model_id in ("M3", "M5"):
        response["sar"] = {
            "pre": {
                "preview": encode_png(inputs["sar_pre"]["preview"]),
                "shape": [2, SAR_CROP_SIZE, SAR_CROP_SIZE],
                "center": inputs["sar_pre"]["center"],
                "window": inputs["sar_pre"]["window"],
                "crs": inputs["sar_pre"]["crs"],
                "normalization": inputs["sar_pre"]["normalization"],
            },
            "post": {
                "preview": encode_png(inputs["sar_post"]["preview"]),
                "shape": [2, SAR_CROP_SIZE, SAR_CROP_SIZE],
                "center": inputs["sar_post"]["center"],
                "window": inputs["sar_post"]["window"],
                "crs": inputs["sar_post"]["crs"],
                "normalization": inputs["sar_post"]["normalization"],
            },
        }

    response["status"] = (
        "Crops extracted from uploaded satellite scenes successfully"
    )

    return response


# =========================================================
# PREDICT DIRECTLY FROM UPLOADED SCENES
# =========================================================

@app.post("/predict-uploaded-building")
def predict_uploaded_building_endpoint(
    request: UploadedBuildingRequest,
):
    session = load_upload_session(request.session_id)

    model_id = validate_session_model(
        session,
        request.model_id,
    )

    building_uid = request.building_uid.strip()

    if not building_uid:
        raise HTTPException(
            status_code=400,
            detail="A building UID is required.",
        )

    if building_uid not in session["buildings"]:
        raise HTTPException(
            status_code=404,
            detail="Building UID was not found in this upload session.",
        )

    try:
        inputs = extract_uploaded_inputs(
            session,
            building_uid,
            model_id,
        )

        result = predict_uploaded_building(
            building_uid=building_uid,
            model_id=model_id,
            optical_pre=(
                inputs["optical_pre"]["image"]
                if inputs["optical_pre"] is not None
                else None
            ),
            optical_post=(
                inputs["optical_post"]["image"]
                if inputs["optical_post"] is not None
                else None
            ),
            sar_pre=(
                inputs["sar_pre"]["raw"]
                if inputs["sar_pre"] is not None
                else None
            ),
            sar_post=(
                inputs["sar_post"]["raw"]
                if inputs["sar_post"] is not None
                else None
            ),
        )

        result["session_id"] = request.session_id

        return result

    except HTTPException:
        raise

    except (ValueError, FileNotFoundError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception as error:
        print(
            f"Uploaded-scene prediction error for building "
            f"{building_uid}, model {model_id}: {error}"
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "Uploaded-scene prediction failed. "
                "Check the backend terminal for details."
            ),
        )


# =========================================================
# EXISTING: SELECTED BUILDING PAIRED-DATASET CROP EXTRACTION
# =========================================================

@app.post("/extract-building-crops")
def extract_building_crops(request: BuildingCropRequest):
    building_uid = request.building_uid.strip()

    if not building_uid:
        raise HTTPException(
            status_code=400,
            detail="A building UID is required.",
        )

    row = load_metadata_row(building_uid)

    required_fields = [
        "sample_id",
        "unit_id",
        "optical_centroid_x",
        "optical_centroid_y",
        "sar_pre_row",
        "sar_pre_col",
        "sar_post_row",
        "sar_post_col",
        "optical_pre",
        "optical_post",
        "sar_pre",
        "sar_post",
    ]

    missing_fields = [
        field for field in required_fields if not row.get(field)
    ]

    if missing_fields:
        raise HTTPException(
            status_code=400,
            detail=(
                "Paired metadata is incomplete. Missing fields: "
                + ", ".join(missing_fields)
            ),
        )

    optical_pre_path = resolve_dataset_path(row["optical_pre"])
    optical_post_path = resolve_dataset_path(row["optical_post"])
    sar_pre_path = resolve_dataset_path(row["sar_pre"])
    sar_post_path = resolve_dataset_path(row["sar_post"])

    optical_pre = extract_optical_crop(
        optical_pre_path,
        row["optical_centroid_x"],
        row["optical_centroid_y"],
    )

    optical_post = extract_optical_crop(
        optical_post_path,
        row["optical_centroid_x"],
        row["optical_centroid_y"],
    )

    sar_pre = extract_sar_crop(
        sar_pre_path,
        row["sar_pre_row"],
        row["sar_pre_col"],
    )

    sar_post = extract_sar_crop(
        sar_post_path,
        row["sar_post_row"],
        row["sar_post_col"],
    )

    return {
        "building_uid": building_uid,
        "sample_id": row["sample_id"],
        "unit_id": row["unit_id"],
        "crop_sizes": {
            "optical": OPTICAL_CROP_SIZE,
            "sar": SAR_CROP_SIZE,
        },
        "optical": {
            "pre": {
                "preview": encode_png(optical_pre["image"]),
                "width": OPTICAL_CROP_SIZE,
                "height": OPTICAL_CROP_SIZE,
                "center": optical_pre["center"],
                "origin": optical_pre["origin"],
                "preprocessing": "RGB, float32, divided by 255",
            },
            "post": {
                "preview": encode_png(optical_post["image"]),
                "width": OPTICAL_CROP_SIZE,
                "height": OPTICAL_CROP_SIZE,
                "center": optical_post["center"],
                "origin": optical_post["origin"],
                "preprocessing": "RGB, float32, divided by 255",
            },
        },
        "sar": {
            "pre": {
                "preview": encode_png(sar_pre["preview"]),
                "normalized_tensor": sar_pre["normalized"].tolist(),
                "shape": [2, SAR_CROP_SIZE, SAR_CROP_SIZE],
                "center": sar_pre["center"],
                "window": sar_pre["window"],
                "normalization": (
                    "Shared KD3 training-split mean and standard deviation"
                ),
            },
            "post": {
                "preview": encode_png(sar_post["preview"]),
                "normalized_tensor": sar_post["normalized"].tolist(),
                "shape": [2, SAR_CROP_SIZE, SAR_CROP_SIZE],
                "center": sar_post["center"],
                "window": sar_post["window"],
                "normalization": (
                    "Shared KD3 training-split mean and standard deviation"
                ),
            },
        },
        "status": "Paired optical and SAR crops extracted successfully",
    }


# =========================================================
# EXISTING: SELECTED BUILDING PAIRED-DATASET INFERENCE
# =========================================================

@app.post("/predict-building")
def predict_building_endpoint(request: BuildingPredictionRequest):
    building_uid = request.building_uid.strip()
    model_id = validate_model_id(request.model_id)

    if not building_uid:
        raise HTTPException(
            status_code=400,
            detail="A building UID is required.",
        )

    try:
        row = load_metadata_row(building_uid)

        required_fields = [
            "sample_id",
            "sar_pre",
            "sar_post",
            "sar_pre_row",
            "sar_pre_col",
            "sar_post_row",
            "sar_post_col",
        ]

        if model_id in ("M3", "M4"):
            required_fields.extend([
                "optical_pre",
                "optical_post",
            ])

        missing_fields = [
            field for field in required_fields if not row.get(field)
        ]

        if missing_fields:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Paired metadata is incomplete. Missing fields: "
                    + ", ".join(missing_fields)
                ),
            )

        if model_id in ("M3", "M5"):
            resolve_dataset_path(row["sar_pre"])
            resolve_dataset_path(row["sar_post"])

        if model_id in ("M3", "M4"):
            resolve_dataset_path(row["optical_pre"])
            resolve_dataset_path(row["optical_post"])

        return predict_building(
            row=row,
            building_uid=building_uid,
            model_id=model_id,
        )

    except HTTPException:
        raise

    except (ValueError, FileNotFoundError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception as error:
        print(
            f"Prediction error for building {building_uid}, "
            f"model {model_id}: {error}"
        )

        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Check the backend terminal.",
        )