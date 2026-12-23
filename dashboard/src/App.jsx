
import { useEffect, useMemo, useState } from "react";

import {
  ArrowRight,
  ArrowUpRight,
  Satellite,
  Layers3,
  BrainCircuit,
  Activity,
  Menu,
  ChevronLeft,
  Network,
  Image,
  MapPin,
  FileJson,
} from "lucide-react";

import {
  MapContainer,
  TileLayer,
  GeoJSON,
  useMap,
} from "react-leaflet";

import L from "leaflet";

import "leaflet/dist/leaflet.css";
import "./App.css";

// =====================================================
// MODEL CONFIGURATIONS
// =====================================================

const modelOptions = [
  {
    name: "M3",
    title: "Multimodal Teacher",
    role: "TEACHER MODEL",
    description:
      "A multimodal architecture designed to learn complementary representations from optical and SAR observations.",
    modalities: ["Optical pre", "Optical post", "SAR pre", "SAR post"],
    architecture: "Swin Large + VMamba Small",
    experiment:
      "Multimodal feature learning with optical, SAR, and fused prediction branches.",
    distillation:
      "Provides modality-specific and multimodal supervision for student experiments.",
    objective:
      "Investigate the contribution of complementary optical and SAR information to building damage assessment.",
  },
  {
    name: "M4",
    title: "Optical Student",
    role: "OPTICAL KNOWLEDGE DISTILLATION",
    description:
      "A modality-specific student trained to perform building damage assessment using optical imagery.",
    modalities: ["Optical pre", "Optical post"],
    architecture: "Siamese Swin Transformer",
    experiment:
      "Optical-only student training under a knowledge-distillation framework.",
    distillation:
      "Uses M3 optical-only optical logits as teacher supervision.",
    objective:
      "Study knowledge transfer from the multimodal teacher to an optical-only student.",
  },
  {
    name: "M5",
    title: "SAR Student V3",
    role: "SAR KNOWLEDGE DISTILLATION",
    description:
      "A SAR-specific student designed to assess building damage using pre- and post-disaster radar observations.",
    modalities: ["SAR pre", "SAR post"],
    architecture: "Siamese VMamba",
    experiment:
      "SAR-only student training with weighted classification loss and knowledge distillation.",
    distillation:
      "Uses M3 full multimodal fused logits as teacher supervision.",
    objective:
      "Investigate whether multimodal teacher knowledge can support damage assessment when optical imagery is unavailable.",
  },
];

// =====================================================
// REQUIRED INPUT SCENES
// =====================================================

const requiredScenes = {
  M3: [
    {
      key: "optical_pre",
      label: "Optical · Pre-disaster",
      type: "OPTICAL",
      timing: "PRE-DISASTER",
      format: "PNG / JPEG",
    },
    {
      key: "optical_post",
      label: "Optical · Post-disaster",
      type: "OPTICAL",
      timing: "POST-DISASTER",
      format: "PNG / JPEG",
    },
    {
      key: "sar_pre",
      label: "SAR · Pre-disaster",
      type: "SAR",
      timing: "PRE-DISASTER",
      format: "GeoTIFF",
    },
    {
      key: "sar_post",
      label: "SAR · Post-disaster",
      type: "SAR",
      timing: "POST-DISASTER",
      format: "GeoTIFF",
    },
  ],

  M4: [
    {
      key: "optical_pre",
      label: "Optical · Pre-disaster",
      type: "OPTICAL",
      timing: "PRE-DISASTER",
      format: "PNG / JPEG",
    },
    {
      key: "optical_post",
      label: "Optical · Post-disaster",
      type: "OPTICAL",
      timing: "POST-DISASTER",
      format: "PNG / JPEG",
    },
  ],

  M5: [
    {
      key: "sar_pre",
      label: "SAR · Pre-disaster",
      type: "SAR",
      timing: "PRE-DISASTER",
      format: "GeoTIFF",
    },
    {
      key: "sar_post",
      label: "SAR · Post-disaster",
      type: "SAR",
      timing: "POST-DISASTER",
      format: "GeoTIFF",
    },
  ],
};

// =====================================================
// OPTICAL IMAGE INSPECTION
// =====================================================

const inspectOpticalImage = (file) =>
  new Promise((resolve, reject) => {
    const image = new window.Image();
    const objectUrl = URL.createObjectURL(file);

    image.onload = () => {
      resolve({
        filename: file.name,
        width: image.naturalWidth,
        height: image.naturalHeight,
        bands: "RGB image",
        crs: null,
        bounds: null,
        resolution: null,
        data_types: null,
        nodata: null,
        format: file.type || "Image",
        status: "Optical image inspected successfully",
      });

      URL.revokeObjectURL(objectUrl);
    };

    image.onerror = () => {
      URL.revokeObjectURL(objectUrl);
      reject(new Error("The selected optical image could not be opened."));
    };

    image.src = objectUrl;
  });

// =====================================================
// MAP BOUNDS FITTING
// =====================================================

function FitFootprintBounds({ geojson }) {
  const map = useMap();

  useEffect(() => {
    if (!geojson?.features?.length) return;

    const layer = L.geoJSON(geojson);
    const bounds = layer.getBounds();

    if (bounds.isValid()) {
      map.fitBounds(bounds, {
        padding: [35, 35],
        maxZoom: 19,
      });
    }
  }, [map, geojson]);

  return null;
}

// =====================================================
// INTERACTIVE BUILDING FOOTPRINT MAP
// =====================================================

function FootprintMap({ result, modelName, sessionId }) {
  const [selectedBuilding, setSelectedBuilding] = useState(null);

  const [cropResult, setCropResult] = useState(null);
  const [cropLoading, setCropLoading] = useState(false);
  const [cropError, setCropError] = useState("");

  const [predictionResult, setPredictionResult] = useState(null);
  const [predictionLoading, setPredictionLoading] = useState(false);
  const [predictionError, setPredictionError] = useState("");

  const geojson = useMemo(() => {
    if (!result?.features?.length) return null;

    return {
      type: "FeatureCollection",
      features: result.features.map((feature) => ({
        type: "Feature",
        id: feature.feature_id,
        geometry: feature.geometry,
        properties: {
          feature_id: feature.feature_id,
          building_uid: feature.building_uid,
          geometry_type: feature.geometry_type,
          bounds: feature.bounds,
          centroid: feature.centroid,
        },
      })),
    };
  }, [result]);

  const selectedFeature = result?.features?.find(
    (feature) => feature.feature_id === selectedBuilding
  );

  // =====================================================
  // EXTRACT PAIRED BUILDING CROPS
  // =====================================================
  useEffect(() => {
  if (!selectedBuilding || !sessionId || !modelName) {
    setCropResult(null);
    setCropError("");
    setCropLoading(false);
    return;
  }

  const feature = result?.features?.find(
    (item) => item.feature_id === selectedBuilding
  );

  const uid = feature?.building_uid;

  if (!uid) {
    setCropResult(null);
    setCropError("This building has no building UID.");
    setCropLoading(false);
    return;
  }

  let cancelled = false;

  const extractCrops = async () => {
    setCropLoading(true);
    setCropResult(null);
    setCropError("");

    try {
      const response = await fetch(
        "http://127.0.0.1:8001/extract-uploaded-building-crops",
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            session_id: sessionId,
            building_uid: uid,
            model_id: modelName,
          }),
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : "Could not extract uploaded building crops."
        );
      }

      if (!cancelled) {
        setCropResult(data);
      }
    } catch (error) {
      if (!cancelled) {
        setCropError(error.message || "Crop extraction failed.");
      }
    } finally {
      if (!cancelled) {
        setCropLoading(false);
      }
    }
  };

  extractCrops();

  return () => {
    cancelled = true;
  };
}, [selectedBuilding, result, modelName, sessionId]);

  // =====================================================
  // RUN SELECTED MODEL INFERENCE
  // =====================================================

  useEffect(() => {
    if (!selectedBuilding || !modelName) {
      setPredictionResult(null);
      setPredictionError("");
      setPredictionLoading(false);
      return;
    }

    const feature = result?.features?.find(
      (item) => item.feature_id === selectedBuilding
    );

    const uid = feature?.building_uid;

    if (!uid) {
      setPredictionResult(null);
      setPredictionError("This building has no building UID.");
      setPredictionLoading(false);
      return;
    }

    let cancelled = false;

    const runPrediction = async () => {
      setPredictionLoading(true);
      setPredictionResult(null);
      setPredictionError("");

      try {
        const response = await fetch(
          "http://127.0.0.1:8001/predict-uploaded-building",
          {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
            },
            body: JSON.stringify({
  session_id: sessionId,
  building_uid: uid,
  model_id: modelName,
}),
          }
        );

        const data = await response.json();

        if (!response.ok) {
          throw new Error(
            typeof data.detail === "string"
              ? data.detail
              : `Prediction failed for ${modelName}.`
          );
        }

        if (!cancelled) {
          setPredictionResult(data);
        }
      } catch (error) {
        if (!cancelled) {
          setPredictionError(
            error.message || "Building damage prediction failed."
          );
        }
      } finally {
        if (!cancelled) {
          setPredictionLoading(false);
        }
      }
    };

    runPrediction();

    return () => {
      cancelled = true;
    };
  }, [selectedBuilding, modelName, result, sessionId]);

  if (!geojson || !geojson.features.length) {
    return null;
  }

  const firstCentroid = result.features[0]?.centroid;

  const initialCenter = firstCentroid
    ? [firstCentroid.latitude, firstCentroid.longitude]
    : [14.389, -90.814];

  // =====================================================
  // MAP STYLING
  // =====================================================

  const polygonStyle = (feature) => {
    const isSelected =
      feature.properties.feature_id === selectedBuilding;

    return {
      color: isSelected ? "#ff8a00" : "#0071e3",
      weight: isSelected ? 4 : 2,
      opacity: 1,
      fillColor: isSelected ? "#ffb347" : "#3388ff",
      fillOpacity: isSelected ? 0.48 : 0.24,
    };
  };

  const onEachBuilding = (feature, layer) => {
    const featureId = feature.properties.feature_id;

    layer.bindTooltip(`Building: ${featureId}`, {
      sticky: true,
      direction: "top",
    });

    layer.on({
      click: () => {
        setSelectedBuilding(featureId);
      },
    });
  };

  // =====================================================
  // REUSABLE CROP CARD
  // =====================================================

  const CropCard = ({ title, crop, modality }) => {
    if (!crop) return null;

    return (
      <div
        style={{
          border: "1px solid #e5e5e5",
          borderRadius: "16px",
          padding: "16px",
          background: "#fff",
          minWidth: 0,
        }}
      >
        <div className="section-eyebrow">{modality}</div>

        <h4 style={{ margin: "9px 0 13px", fontSize: "17px" }}>
          {title}
        </h4>

        <img
          src={crop.preview}
          alt={`${title} extracted building crop`}
          style={{
            width: "100%",
            aspectRatio: "1 / 1",
            objectFit: "contain",
            background: "#171717",
            borderRadius: "10px",
            display: "block",
          }}
        />

        <div
          style={{
            marginTop: "13px",
            fontSize: "12px",
            color: "#666",
            lineHeight: 1.8,
            overflowWrap: "anywhere",
          }}
        >
          <div>
            <strong>Dimensions:</strong>{" "}
            {crop.width || crop.shape?.[2]} ×{" "}
            {crop.height || crop.shape?.[1]} px
          </div>

          {crop.center && (
            <div>
              <strong>Centre:</strong>{" "}
              {crop.center.x !== undefined
                ? `x ${crop.center.x}, y ${crop.center.y}`
                : `row ${crop.center.row}, col ${crop.center.col}`}
            </div>
          )}

          {crop.origin && (
            <div>
              <strong>Crop origin:</strong>{" "}
              x {crop.origin.x}, y {crop.origin.y}
            </div>
          )}

          {crop.window && (
            <div>
              <strong>Window:</strong>{" "}
              rows {crop.window.row_start}–{crop.window.row_end},{" "}
              columns {crop.window.col_start}–{crop.window.col_end}
            </div>
          )}

          {crop.preprocessing && (
            <div>
              <strong>Preprocessing:</strong> {crop.preprocessing}
            </div>
          )}

          {crop.normalization && (
            <div>
              <strong>Normalization:</strong> {crop.normalization}
            </div>
          )}

          {crop.shape && (
            <div>
              <strong>Tensor shape:</strong>{" "}
              [{crop.shape.join(", ")}]
            </div>
          )}
        </div>
      </div>
    );
  };

  // =====================================================
  // PREDICTION RESULT PANEL
  // =====================================================

  const damageClasses = [
    { key: "no-damage", label: "No damage" },
    { key: "minor-damage", label: "Minor damage" },
    { key: "major-damage", label: "Major damage" },
    { key: "destroyed", label: "Destroyed" },
  ];

  const predictionColors = {
    "no-damage": "#16834a",
    "minor-damage": "#d69b18",
    "major-damage": "#e07825",
    destroyed: "#c62828",
  };

  const PredictionPanel = () => {
    if (!modelName) {
      return (
        <div
          style={{
            marginTop: "18px",
            padding: "18px",
            background: "#fff8e8",
            borderRadius: "12px",
            color: "#8a6415",
            fontSize: "13px",
          }}
        >
          Select a model before running building damage assessment.
        </div>
      );
    }

    if (predictionLoading) {
      return (
        <div
          style={{
            marginTop: "18px",
            padding: "22px",
            background: "#fff",
            border: "1px solid #e5e5e5",
            borderRadius: "14px",
            color: "#666",
            fontSize: "13px",
          }}
        >
          Running {modelName} inference on the selected building...
        </div>
      );
    }

    if (predictionError) {
      return (
        <div
          style={{
            marginTop: "18px",
            padding: "16px",
            background: "#fff0f0",
            borderRadius: "12px",
            color: "#c62828",
            fontSize: "13px",
            lineHeight: 1.7,
          }}
        >
          <strong>Prediction error</strong>
          <div>{predictionError}</div>
        </div>
      );
    }

    if (!predictionResult) return null;

    const predictedClass = predictionResult.prediction;
    const predictedColor =
      predictionColors[predictedClass] || "#0071e3";

    return (
      <div
        style={{
          marginTop: "20px",
          padding: "22px",
          background: "#fff",
          border: "1px solid #e5e5e5",
          borderRadius: "16px",
        }}
      >
        <div className="section-eyebrow">
          MODEL INFERENCE · {predictionResult.model_id}
        </div>

        <h3 style={{ fontSize: "23px", margin: "12px 0 18px" }}>
          Building damage prediction
        </h3>

        <div
          style={{
            padding: "22px",
            borderRadius: "14px",
            background: "#f5f7f9",
            borderLeft: `5px solid ${predictedColor}`,
          }}
        >
          <div
            style={{
              fontSize: "11px",
              color: "#777",
              fontWeight: 600,
              letterSpacing: "1px",
            }}
          >
            PREDICTED DAMAGE CLASS
          </div>

          <div
            style={{
              marginTop: "9px",
              fontSize: "27px",
              fontWeight: 700,
              color: predictedColor,
              textTransform: "capitalize",
            }}
          >
            {predictedClass.replaceAll("-", " ")}
          </div>

          <div
            style={{
              fontSize: "34px",
              fontWeight: 700,
              marginTop: "5px",
            }}
          >
            {(predictionResult.confidence * 100).toFixed(2)}%
          </div>

          <div style={{ fontSize: "12px", color: "#777" }}>
            Model confidence
          </div>
        </div>

        <h4 style={{ margin: "24px 0 15px", fontSize: "16px" }}>
          Class probabilities
        </h4>

        <div style={{ display: "grid", gap: "16px" }}>
          {damageClasses.map((damageClass) => {
            const probability =
              predictionResult.probabilities?.[damageClass.key] ?? 0;

            const percentage = probability * 100;

            return (
              <div key={damageClass.key}>
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    gap: "12px",
                    fontSize: "13px",
                    marginBottom: "7px",
                  }}
                >
                  <span>{damageClass.label}</span>
                  <strong>{percentage.toFixed(2)}%</strong>
                </div>

                <div
                  style={{
                    height: "9px",
                    borderRadius: "20px",
                    background: "#eeeeef",
                    overflow: "hidden",
                  }}
                >
                  <div
                    style={{
                      width: `${Math.min(100, Math.max(0, percentage))}%`,
                      height: "100%",
                      borderRadius: "20px",
                      background: predictionColors[damageClass.key],
                      transition: "width 0.3s ease",
                    }}
                  />
                </div>
              </div>
            );
          })}
        </div>

        <div
          style={{
            marginTop: "22px",
            paddingTop: "15px",
            borderTop: "1px solid #eee",
            display: "grid",
            gap: "8px",
            fontSize: "12px",
            color: "#777",
          }}
        >
          <div>
            <strong>Model:</strong> {predictionResult.model_id}
          </div>
          <div>
            <strong>Inference device:</strong> {predictionResult.device}
          </div>
          <div>
            <strong>Sample:</strong> {predictionResult.sample_id}
          </div>
          <div style={{ color: "#16834a" }}>
            {predictionResult.status}
          </div>
        </div>
      </div>
    );
  };

  // =====================================================
  // MAP AND SELECTED BUILDING INTERFACE
  // =====================================================

  return (
    <div style={{ marginTop: "28px" }}>
      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          flexWrap: "wrap",
          gap: "12px",
          marginBottom: "16px",
        }}
      >
        <div>
          <div className="section-eyebrow">
            GEOSPATIAL VISUALIZATION
          </div>

          <h3 style={{ fontSize: "23px", margin: "9px 0 0" }}>
            Building footprint map
          </h3>
        </div>

        <div
          style={{
            padding: "9px 14px",
            borderRadius: "30px",
            background: "#edf5ff",
            color: "#0066cc",
            fontSize: "12px",
            fontWeight: 600,
          }}
        >
          {result.building_count} mapped buildings
        </div>
      </div>

      <div
        style={{
          height: "480px",
          width: "100%",
          borderRadius: "18px",
          overflow: "hidden",
          border: "1px solid #dedee2",
          position: "relative",
          zIndex: 0,
        }}
      >
        <MapContainer
          center={initialCenter}
          zoom={16}
          scrollWheelZoom={true}
          style={{ height: "100%", width: "100%" }}
        >
          <TileLayer
            attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
            url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
          />

          <FitFootprintBounds geojson={geojson} />

          <GeoJSON
            key={`${result.filename}-${selectedBuilding || "none"}`}
            data={geojson}
            style={polygonStyle}
            onEachFeature={onEachBuilding}
          />
        </MapContainer>
      </div>

      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          alignItems: "center",
          gap: "18px",
          marginTop: "15px",
          fontSize: "12px",
          color: "#777",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "7px" }}>
          <span
            style={{
              width: "13px",
              height: "13px",
              borderRadius: "3px",
              background: "#3388ff",
              border: "1px solid #0071e3",
            }}
          />
          Building footprint
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: "7px" }}>
          <span
            style={{
              width: "13px",
              height: "13px",
              borderRadius: "3px",
              background: "#ffb347",
              border: "1px solid #ff8a00",
            }}
          />
          Selected building
        </div>

        <span>
          Click a polygon to inspect its details, extract its crops,
          and run model inference.
        </span>
      </div>

      {!selectedFeature ? (
        <div
          style={{
            marginTop: "18px",
            padding: "16px",
            borderRadius: "12px",
            background: "#f5f5f7",
            color: "#777",
            fontSize: "13px",
          }}
        >
          No building selected. Click any polygon on the map to view
          its geographic details, paired crops, and model prediction.
        </div>
      ) : (
        <>
          {/* SELECTED BUILDING DETAILS */}

          <div
            style={{
              marginTop: "20px",
              padding: "20px",
              border: "1px solid #e5e5e5",
              borderRadius: "16px",
              background: "#fafafa",
            }}
          >
            <div className="section-eyebrow">SELECTED BUILDING</div>

            <h3 style={{ fontSize: "21px", margin: "10px 0 15px" }}>
              {selectedFeature.feature_id}
            </h3>

            <div style={{ fontSize: "13px", lineHeight: 1.9, color: "#666" }}>
              <div>
                <strong>Geometry:</strong> {selectedFeature.geometry_type}
              </div>

              <div>
                <strong>Building UID:</strong>{" "}
                {selectedFeature.building_uid || "Not available"}
              </div>

              <div>
                <strong>Centroid longitude:</strong>{" "}
                {selectedFeature.centroid.longitude}
              </div>

              <div>
                <strong>Centroid latitude:</strong>{" "}
                {selectedFeature.centroid.latitude}
              </div>

              <div><strong>West:</strong> {selectedFeature.bounds.west}</div>
              <div><strong>South:</strong> {selectedFeature.bounds.south}</div>
              <div><strong>East:</strong> {selectedFeature.bounds.east}</div>
              <div><strong>North:</strong> {selectedFeature.bounds.north}</div>
            </div>
          </div>

          {/* MODEL PREDICTION */}

          <section
            style={{
              marginTop: "24px",
              padding: "22px",
              border: "1px solid #e5e5e5",
              borderRadius: "18px",
              background: "#f8f9fb",
            }}
          >
            <div className="section-eyebrow">
              AUTOMATED DAMAGE ASSESSMENT
            </div>

            <h3 style={{ fontSize: "23px", margin: "10px 0" }}>
              Model prediction
            </h3>

            <p style={{ color: "#777", fontSize: "13px", lineHeight: 1.7 }}>
              Selected model:{" "}
              <strong>{modelName || "No model selected"}</strong>
            </p>

            <PredictionPanel />
          </section>

          {/* PAIRED CROPS */}

          <section
            style={{
              marginTop: "24px",
              padding: "22px",
              border: "1px solid #e5e5e5",
              borderRadius: "18px",
              background: "#f8f9fb",
            }}
          >
            <div className="section-eyebrow">
              PAIRED BUILDING-CENTRED INPUTS
            </div>

            <h3 style={{ fontSize: "23px", margin: "10px 0" }}>
              Optical and SAR crop extraction
            </h3>

            {cropLoading && (
              <p style={{ color: "#666", fontSize: "13px" }}>
                Extracting paired crops from the verified dataset metadata...
              </p>
            )}

            {cropError && (
              <div
                style={{
                  marginTop: "15px",
                  padding: "14px",
                  borderRadius: "10px",
                  background: "#fff0f0",
                  color: "#c62828",
                  fontSize: "13px",
                  lineHeight: 1.6,
                }}
              >
                {cropError}
              </div>
            )}

            {cropResult && (
              <>
                <div
                  style={{
                    marginTop: "15px",
                    padding: "14px",
                    borderRadius: "12px",
                    background: "#eaf7ef",
                    color: "#176b3a",
                    fontSize: "13px",
                    lineHeight: 1.8,
                  }}
                >
                  <strong>{cropResult.status}</strong>
                  <div>Sample: {cropResult.sample_id}</div>
                  <div>Unit: {cropResult.unit_id}</div>
                  <div>
                    Optical crop: {cropResult.crop_sizes?.optical} ×{" "}
                    {cropResult.crop_sizes?.optical} px
                  </div>
                  <div>
                    SAR crop: {cropResult.crop_sizes?.sar} ×{" "}
                    {cropResult.crop_sizes?.sar} px
                  </div>
                </div>

                <h4 style={{ marginTop: "24px", fontSize: "17px" }}>
                  Optical observations
                </h4>

                <div
                  style={{
                    display: "grid",
                    gridTemplateColumns: "repeat(auto-fit, minmax(210px, 1fr))",
                    gap: "15px",
                    marginTop: "14px",
                  }}
                >
                  <CropCard
                    title="Pre-disaster"
                    modality="OPTICAL · RGB"
                    crop={cropResult.optical?.pre}
                  />

                  <CropCard
                    title="Post-disaster"
                    modality="OPTICAL · RGB"
                    crop={cropResult.optical?.post}
                  />
                </div>

                <h4 style={{ marginTop: "26px", fontSize: "17px" }}>
                  SAR observations
                </h4>

                <p style={{ color: "#777", fontSize: "12px", lineHeight: 1.7 }}>
                  The previews are visual representations of the two-channel
                  SAR crops. The normalized tensors are retained in the
                  extraction response for the model input pipeline.
                </p>

                <div
                  style={{
                    display: "grid",
                    gridTemplateColumns: "repeat(auto-fit, minmax(210px, 1fr))",
                    gap: "15px",
                    marginTop: "14px",
                  }}
                >
                  <CropCard
                    title="Pre-disaster"
                    modality="SAR · 2 CHANNELS"
                    crop={cropResult.sar?.pre}
                  />

                  <CropCard
                    title="Post-disaster"
                    modality="SAR · 2 CHANNELS"
                    crop={cropResult.sar?.post}
                  />
                </div>
              </>
            )}
          </section>
        </>
      )}

      <p
        style={{
          color: "#888",
          fontSize: "12px",
          lineHeight: 1.7,
          marginTop: "16px",
        }}
      >
        Crops are extracted directly from the uploaded pre-disaster and
        post-disaster satellite scenes using the selected model's
        preprocessing configuration. Ground-truth damage labels are not
        displayed.
      </p>
    </div>
  );
}
// =====================================================
// MODEL CARD COMPONENT
// =====================================================

function ModelCard({ model, onSelect }) {
  return (
    <div
      onClick={() => onSelect(model)}
      style={{
        border: "1px solid #e5e5e5",
        borderRadius: "20px",
        padding: "28px",
        background: "#fff",
        cursor: "pointer",
        transition: "all 0.2s ease",
      }}
      onMouseEnter={(event) => {
        event.currentTarget.style.borderColor = "#0071e3";
        event.currentTarget.style.transform = "translateY(-4px)";
      }}
      onMouseLeave={(event) => {
        event.currentTarget.style.borderColor = "#e5e5e5";
        event.currentTarget.style.transform = "translateY(0)";
      }}
    >
      <div className="section-eyebrow">{model.role}</div>

      <h2 style={{ fontSize: "32px", margin: "18px 0 8px" }}>
        {model.name}
      </h2>

      <h3 style={{ fontSize: "19px", margin: "0 0 15px" }}>
        {model.title}
      </h3>

      <p style={{ color: "#777", lineHeight: 1.7 }}>
        {model.description}
      </p>

      <div style={{ marginTop: "22px" }}>
        <div className="section-eyebrow">ARCHITECTURE</div>
        <p style={{ fontWeight: 600 }}>{model.architecture}</p>
      </div>

      <div style={{ marginTop: "18px" }}>
        <div className="section-eyebrow">INPUT MODALITIES</div>
        <p style={{ color: "#666", lineHeight: 1.7 }}>
          {model.modalities.join(" · ")}
        </p>
      </div>

      <div
        style={{
          display: "flex",
          alignItems: "center",
          gap: "8px",
          color: "#0071e3",
          fontWeight: 600,
          marginTop: "24px",
        }}
      >
        Explore model <ArrowUpRight size={17} />
      </div>
    </div>
  );
}
// =====================================================
// MAIN APPLICATION
// =====================================================

function App() {
  const [currentPage, setCurrentPage] = useState("home");
  const [selectedModel, setSelectedModel] = useState(null);

  const [uploadedFiles, setUploadedFiles] = useState({});
  const [inspectionResults, setInspectionResults] = useState({});
  const [inspectionErrors, setInspectionErrors] = useState({});
  const [inspecting, setInspecting] = useState({});

  const [footprintFile, setFootprintFile] = useState(null);
  const [footprintResult, setFootprintResult] = useState(null);
  const [footprintError, setFootprintError] = useState("");
  const [footprintInspecting, setFootprintInspecting] = useState(false);
  const [uploadSessionId, setUploadSessionId] = useState(null);

  const [datasetEvents, setDatasetEvents] = useState([]);
  const [selectedDisaster, setSelectedDisaster] = useState("");
  const [datasetScenes, setDatasetScenes] = useState([]);
  const [selectedDatasetScene, setSelectedDatasetScene] = useState("");
  const [datasetLoading, setDatasetLoading] = useState(false);
  const [datasetError, setDatasetError] = useState("");

  // =====================================================
  // NAVIGATION
  // =====================================================

  const goHome = (event) => {
    event?.preventDefault();
    setCurrentPage("home");
    setSelectedModel(null);
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const goToModels = (event) => {
    event?.preventDefault();
    setCurrentPage("models");
    setSelectedModel(null);
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const goToDesign = (event) => {
    event?.preventDefault();
    setCurrentPage("design");
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const goToUpload = () => {
    setCurrentPage("upload");
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  // =====================================================
  // SATELLITE SCENE FILE SELECTION
  // =====================================================

  const handleFileSelection = (key, file) => {
  if (!file) return;

  const isOptical = key.startsWith("optical");

  const validFile = isOptical
    ? /\.(png|jpg|jpeg)$/i.test(file.name)
    : /\.(tif|tiff)$/i.test(file.name);

  if (!validFile) {
    setInspectionErrors((previous) => ({
      ...previous,
      [key]: isOptical
        ? "Please select an optical PNG, JPG or JPEG image."
        : "Please select a SAR GeoTIFF (.tif or .tiff) file.",
    }));
    return;
  }

  setUploadedFiles((previous) => ({
    ...previous,
    [key]: file,
  }));

  setInspectionResults((previous) => ({
    ...previous,
    [key]: null,
  }));

  setInspectionErrors((previous) => ({
    ...previous,
    [key]: "",
  }));

  setFootprintResult(null);
  setUploadSessionId(null);
};

  // =====================================================
  // SCENE INSPECTION
  // =====================================================

  const inspectScene = async (key) => {
    const file = uploadedFiles[key];

    if (!file) return;

    setInspecting((previous) => ({
      ...previous,
      [key]: true,
    }));

    setInspectionErrors((previous) => ({
      ...previous,
      [key]: "",
    }));

    try {
      let data;

      if (key.startsWith("optical")) {
        data = await inspectOpticalImage(file);
      } else {
        const formData = new FormData();
        formData.append("file", file);

        const response = await fetch(
          "http://127.0.0.1:8001/inspect-geotiff",
          {
            method: "POST",
            body: formData,
          }
        );

        const responseData = await response.json();

        if (!response.ok) {
          throw new Error(
            responseData.detail || "GeoTIFF inspection failed."
          );
        }

        data = responseData;
      }

      setInspectionResults((previous) => ({
        ...previous,
        [key]: data,
      }));
    } catch (error) {
      setInspectionErrors((previous) => ({
        ...previous,
        [key]: error.message || "Could not inspect the selected image.",
      }));
    } finally {
      setInspecting((previous) => ({
        ...previous,
        [key]: false,
      }));
    }
  };

  // =====================================================
  // BUILDING FOOTPRINT FILE SELECTION
  // =====================================================
  const handleFootprintSelection = (file) => {
  setFootprintFile(file);
  setFootprintResult(null);
  setFootprintError("");
  setUploadSessionId(null);
};
  const inspectFootprints = async () => {
  if (!footprintFile || !selectedModel?.name) {
    setFootprintError("Select a model and upload the xBD footprint file.");
    return;
  }

  const modelId = selectedModel.name;
  const required = requiredScenes[modelId] || [];

  const missingScenes = required.filter(
    (scene) => !uploadedFiles[scene.key]
  );

  if (missingScenes.length > 0) {
    setFootprintError(
      `Upload the required satellite scenes first: ${missingScenes
        .map((scene) => scene.label)
        .join(", ")}.`
    );
    return;
  }

  setFootprintInspecting(true);
  setFootprintError("");
  setFootprintResult(null);
  setUploadSessionId(null);

  try {
    const formData = new FormData();

    formData.append("model_id", modelId);
    formData.append("footprint_file", footprintFile);

    required.forEach((scene) => {
      formData.append(scene.key, uploadedFiles[scene.key]);
    });

    const response = await fetch(
      "http://127.0.0.1:8001/upload-scenes",
      {
        method: "POST",
        body: formData,
      }
    );

    const responseData = await response.json();

    if (!response.ok) {
      throw new Error(
        typeof responseData.detail === "string"
          ? responseData.detail
          : "Satellite scene and footprint upload failed."
      );
    }

    setUploadSessionId(responseData.session_id);
    setFootprintResult(responseData);
  } catch (error) {
    setFootprintError(
      error.message || "Could not upload satellite scenes and footprints."
    );
  } finally {
    setFootprintInspecting(false);
  }
};


  // =====================================================
  // PREPARED DISASTER DATASET
  // =====================================================

  useEffect(() => {
    if (currentPage !== "upload") return;

    let cancelled = false;

    fetch("http://127.0.0.1:8001/dataset-events")
      .then(async (response) => {
        const data = await response.json();
        if (!response.ok) {
          throw new Error(data.detail || "Could not load disaster events.");
        }
        if (!cancelled) setDatasetEvents(data.events || []);
      })
      .catch((error) => {
        if (!cancelled) setDatasetError(error.message);
      });

    return () => {
      cancelled = true;
    };
  }, [currentPage]);

  const handleDatasetDisasterChange = async (disaster) => {
    setSelectedDisaster(disaster);
    setSelectedDatasetScene("");
    setDatasetScenes([]);
    setDatasetError("");
    setFootprintResult(null);
    setUploadSessionId(null);

    if (!disaster) return;

    setDatasetLoading(true);

    try {
      const response = await fetch(
        `http://127.0.0.1:8001/dataset-scenes/${encodeURIComponent(disaster)}`
      );
      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Could not load scenes.");
      }

      setDatasetScenes(data.scenes || []);
    } catch (error) {
      setDatasetError(error.message || "Could not load disaster scenes.");
    } finally {
      setDatasetLoading(false);
    }
  };

  const loadPreparedScene = async () => {
    if (!selectedModel?.name || !selectedDisaster || !selectedDatasetScene) {
      setDatasetError("Select a model, disaster event, and scene first.");
      return;
    }

    setDatasetLoading(true);
    setDatasetError("");
    setFootprintError("");
    setFootprintResult(null);
    setUploadSessionId(null);

    try {
      const formData = new FormData();
      formData.append("model_id", selectedModel.name);
      formData.append("disaster", selectedDisaster);
      formData.append("unit_id", selectedDatasetScene);

      const response = await fetch(
        "http://127.0.0.1:8001/load-dataset-scene",
        {
          method: "POST",
          body: formData,
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Could not load prepared scene.");
      }

      setFootprintFile(null);
      setUploadSessionId(data.session_id);
      setFootprintResult(data);
    } catch (error) {
      setDatasetError(error.message || "Could not load prepared scene.");
    } finally {
      setDatasetLoading(false);
    }
  };

  // =====================================================
  // MODEL SELECTION PAGE
  // =====================================================

  if (currentPage === "models") {
    return (
      <div className="website">
        <nav className="navbar">
          <a className="nav-brand" href="#" onClick={goHome}>
            <Satellite size={21} />
            <span>TerraVision</span>
          </a>

          <div className="nav-links">
            <a href="#" onClick={goHome}>Home</a>
            <a href="#model-selection">Models</a>
            <a href="#" onClick={goToDesign}>
              Experimental design
            </a>
          </div>

          <a className="nav-action" href="#model-selection">
            Explore <ArrowUpRight size={15} />
          </a>
        </nav>

        <main>
          <section
            id="model-selection"
            style={{ padding: "90px 8%", background: "#fff" }}
          >
            <button
              onClick={goHome}
              style={{
                display: "flex",
                alignItems: "center",
                gap: "6px",
                background: "none",
                border: "none",
                color: "#0071e3",
                cursor: "pointer",
                marginBottom: "45px",
              }}
            >
              <ChevronLeft size={17} />
              Back to TerraVision
            </button>

            <div className="section-eyebrow">
              RESEARCH WORKSPACE · MODEL ARCHITECTURES
            </div>

            <h1
              style={{
                fontSize: "clamp(42px, 6vw, 72px)",
                letterSpacing: "-3px",
                lineHeight: 1.05,
                margin: "20px 0",
              }}
            >
              Three models.
              <br />
              One research direction.
            </h1>

            <p
              style={{
                maxWidth: "700px",
                fontSize: "18px",
                lineHeight: 1.7,
                color: "#777",
              }}
            >
              Explore the experimental roles, input modalities,
              architectures, and knowledge-distillation pathways
              behind the building damage assessment framework.
            </p>

            <div
              style={{
                display: "grid",
                gridTemplateColumns:
                  "repeat(auto-fit, minmax(260px, 1fr))",
                gap: "22px",
                marginTop: "55px",
              }}
            >
              {modelOptions.map((model) => (
                <ModelCard
  key={model.name}
  model={model}
  onSelect={setSelectedModel}
/>
              ))}
            </div>

            {selectedModel && (
              <section
                style={{
                  marginTop: "50px",
                  padding: "35px",
                  borderRadius: "24px",
                  background: "#f5f5f7",
                }}
              >
                <div className="section-eyebrow">EXPERIMENT DETAILS</div>

                <h2 style={{ fontSize: "36px", margin: "15px 0" }}>
                  {selectedModel.name} · {selectedModel.title}
                </h2>

                <div style={{ marginTop: "28px" }}>
                  <h3>Experimental design</h3>
                  <p style={{ color: "#666", lineHeight: 1.7 }}>
                    {selectedModel.experiment}
                  </p>
                </div>

                <div style={{ marginTop: "25px" }}>
                  <h3>Knowledge distillation</h3>
                  <p style={{ color: "#666", lineHeight: 1.7 }}>
                    {selectedModel.distillation}
                  </p>
                </div>

                <div style={{ marginTop: "25px" }}>
                  <h3>Research objective</h3>
                  <p style={{ color: "#666", lineHeight: 1.7 }}>
                    {selectedModel.objective}
                  </p>
                </div>

                <div
                  style={{
                    display: "flex",
                    gap: "12px",
                    flexWrap: "wrap",
                    marginTop: "25px",
                  }}
                >
                  <button
                    className="primary-button"
                    onClick={goToUpload}
                    style={{ border: "none", cursor: "pointer" }}
                  >
                    Upload satellite scenes <ArrowRight size={16} />
                  </button>

                  <button
                    className="primary-button"
                    onClick={goToDesign}
                    style={{ border: "none", cursor: "pointer" }}
                  >
                    View experimental design <ArrowRight size={16} />
                  </button>
                </div>
              </section>
            )}

            <div style={{ marginTop: "65px" }}>
              <button
                className="primary-button"
                onClick={goToDesign}
                style={{ border: "none", cursor: "pointer" }}
              >
                Explore experimental design <ArrowRight size={16} />
              </button>
            </div>
          </section>
        </main>

        <footer className="site-footer">
          <div className="footer-brand">
            <Satellite size={18} /> TerraVision
          </div>
          <span>Building Damage Assessment Research</span>
          <span>Research workspace · 2026</span>
        </footer>
      </div>
    );
  }

  // =====================================================
  // UPLOAD AND INSPECTION PAGE
  // =====================================================

  if (currentPage === "upload") {
    const scenes = requiredScenes[selectedModel?.name] || [];

    const inspectedCount = scenes.filter(
      (scene) => inspectionResults[scene.key]
    ).length;

    const allScenesInspected =
      scenes.length > 0 && inspectedCount === scenes.length;

    return (
      <div className="website">
        <nav className="navbar">
          <a className="nav-brand" href="#" onClick={goHome}>
            <Satellite size={21} />
            <span>TerraVision</span>
          </a>

          <div className="nav-links">
            <a href="#" onClick={goHome}>Home</a>
            <a href="#" onClick={goToModels}>Models</a>
            <a href="#" onClick={goToDesign}>Experimental design</a>
          </div>
        </nav>

        <main>
          <section style={{ padding: "75px 8%", background: "#fff" }}>
            <button
              onClick={goToModels}
              style={{
                display: "flex",
                alignItems: "center",
                gap: "6px",
                background: "none",
                border: "none",
                color: "#0071e3",
                cursor: "pointer",
                marginBottom: "40px",
              }}
            >
              <ChevronLeft size={17} />
              Back to models
            </button>

            <div className="section-eyebrow">
              TERRAVISION · GEOSPATIAL WORKSPACE
            </div>

            <h1
              style={{
                fontSize: "clamp(42px, 6vw, 68px)",
                letterSpacing: "-3px",
                lineHeight: 1.05,
                margin: "20px 0",
              }}
            >
              Bring your satellite
              <br />
              scenes into focus.
            </h1>

            <p
              style={{
                color: "#777",
                maxWidth: "680px",
                lineHeight: 1.8,
                fontSize: "16px",
              }}
            >
              Upload pre- and post-disaster observations. Optical
              imagery is accepted as PNG or JPEG, while SAR imagery
              is accepted as GeoTIFF. Inspect the inputs before
              proceeding to the next processing stage.
            </p>

            <div
              style={{
                marginTop: "35px",
                padding: "25px",
                borderRadius: "20px",
                background: "#f5f5f7",
              }}
            >
              <div className="section-eyebrow">SELECTED MODEL</div>
              <h2 style={{ margin: "12px 0 5px", fontSize: "28px" }}>
                {selectedModel?.name} · {selectedModel?.title}
              </h2>
              <p style={{ color: "#777", margin: 0 }}>
                Required input scenes: {scenes.length}
              </p>
            </div>

            <h2 style={{ fontSize: "30px", marginTop: "55px" }}>
              Upload satellite scenes
            </h2>

            <p style={{ color: "#777", lineHeight: 1.7 }}>
              Optical: PNG / JPEG (1024 × 1024 original xBD scenes).
              SAR: GeoTIFF. Select matching pre- and post-disaster
              scenes from the same event.
            </p>

            <div
              style={{
                display: "grid",
                gridTemplateColumns:
                  "repeat(auto-fit, minmax(260px, 1fr))",
                gap: "18px",
                marginTop: "28px",
              }}
            >
              {scenes.map((scene) => {
                const result = inspectionResults[scene.key];
                const error = inspectionErrors[scene.key];
                const file = uploadedFiles[scene.key];
                const isInspecting = inspecting[scene.key];
                const isOptical = scene.type === "OPTICAL";

                return (
                  <div
                    key={scene.key}
                    style={{
                      border: "1px solid #e5e5e5",
                      borderRadius: "20px",
                      padding: "24px",
                      background: "#fff",
                      minWidth: 0,
                    }}
                  >
                    <div className="section-eyebrow">
                      {scene.timing} · {scene.type}
                    </div>

                    <h3 style={{ fontSize: "21px", margin: "14px 0" }}>
                      {scene.label}
                    </h3>

                    <div
                      style={{
                        border: "1px dashed #c9c9c9",
                        borderRadius: "15px",
                        padding: "22px 15px",
                        background: "#fafafa",
                        textAlign: "center",
                      }}
                    >
                      {isOptical ? (
                        <Image size={30} color="#777" />
                      ) : (
                        <Satellite size={30} color="#777" />
                      )}

                      <p
                        style={{
                          fontSize: "13px",
                          color: "#777",
                          margin: "12px 0",
                          overflowWrap: "anywhere",
                        }}
                      >
                        {file ? file.name : "Choose a scene"}
                      </p>

                      <div
                        style={{
                          fontSize: "11px",
                          color: "#888",
                          marginBottom: "8px",
                        }}
                      >
                        Accepted format: {scene.format}
                      </div>

                      <input
                        type="file"
                        accept={
                          isOptical
                            ? ".png,.jpg,.jpeg,image/png,image/jpeg"
                            : ".tif,.tiff,image/tiff"
                        }
                        onChange={(event) => {
                          const selectedFile =
                            event.target.files?.[0];

                          if (selectedFile) {
                            handleFileSelection(
                              scene.key,
                              selectedFile
                            );
                          }

                          event.target.value = "";
                        }}
                        style={{
                          width: "100%",
                          fontSize: "12px",
                          marginTop: "8px",
                        }}
                      />
                    </div>

                    {file && (
                      <button
                        className="primary-button"
                        disabled={!!isInspecting}
                        onClick={() => inspectScene(scene.key)}
                        style={{
                          border: "none",
                          cursor: isInspecting ? "wait" : "pointer",
                          justifyContent: "center",
                          width: "100%",
                          marginTop: "16px",
                          opacity: isInspecting ? 0.6 : 1,
                        }}
                      >
                        {isInspecting
                          ? "Inspecting..."
                          : isOptical
                            ? "Inspect Optical Image"
                            : "Inspect GeoTIFF"}

                        {!isInspecting && <ArrowRight size={16} />}
                      </button>
                    )}

                    {error && (
                      <div
                        style={{
                          marginTop: "15px",
                          padding: "12px",
                          borderRadius: "10px",
                          background: "#fff0f0",
                          color: "#c62828",
                          fontSize: "13px",
                          lineHeight: 1.6,
                        }}
                      >
                        {error}
                      </div>
                    )}

                    {result && (
                      <div
                        style={{
                          marginTop: "22px",
                          paddingTop: "18px",
                          borderTop: "1px solid #eee",
                        }}
                      >
                        <div
                          style={{
                            display: "flex",
                            alignItems: "center",
                            gap: "7px",
                            color: "#16834a",
                            fontSize: "13px",
                            fontWeight: 600,
                          }}
                        >
                          <Activity size={16} />
                          Inspection successful
                        </div>

                        <div style={{ marginTop: "17px" }}>
                          {[
                            ["Filename", result.filename],
                            ["Format", result.format || "GeoTIFF"],
                            ["Width", `${result.width} px`],
                            ["Height", `${result.height} px`],
                            ["Bands", result.bands],
                            ["CRS", result.crs || "Not embedded"],
                            [
                              "Resolution",
                              result.resolution?.join(" × ") || "Unavailable",
                            ],
                            [
                              "Data type",
                              result.data_types?.join(", ") || "Not reported",
                            ],
                            ["NoData", result.nodata ?? "Not reported"],
                          ].map(([label, value]) => (
                            <div
                              key={label}
                              style={{
                                display: "flex",
                                justifyContent: "space-between",
                                gap: "12px",
                                padding: "8px 0",
                                borderBottom: "1px solid #f0f0f0",
                                fontSize: "13px",
                              }}
                            >
                              <span style={{ color: "#888" }}>{label}</span>

                              <strong
                                style={{
                                  textAlign: "right",
                                  overflowWrap: "anywhere",
                                }}
                              >
                                {String(value ?? "Unavailable")}
                              </strong>
                            </div>
                          ))}
                        </div>

                        <div style={{ marginTop: "15px" }}>
                          <div className="section-eyebrow">
                            GEOGRAPHIC BOUNDS
                          </div>

                          {result.bounds ? (
                            <p
                              style={{
                                fontSize: "12px",
                                color: "#666",
                                lineHeight: 1.8,
                                overflowWrap: "anywhere",
                              }}
                            >
                              Left: {result.bounds.left}
                              <br />
                              Bottom: {result.bounds.bottom}
                              <br />
                              Right: {result.bounds.right}
                              <br />
                              Top: {result.bounds.top}
                            </p>
                          ) : (
                            <p
                              style={{
                                fontSize: "12px",
                                color: "#888",
                                lineHeight: 1.7,
                              }}
                            >
                              Geographic bounds are not embedded in this
                              optical image. Georeferencing is required
                              before geographic coordinates can be derived.
                            </p>
                          )}
                        </div>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>

            {/* =============================================
                BUILDING FOOTPRINT UPLOAD
            ============================================= */}

            <section
              style={{
                marginTop: "55px",
                padding: "30px",
                border: "1px solid #e5e5e5",
                borderRadius: "22px",
                background: "#fff",
              }}
            >
              <div className="section-eyebrow">
                GEOSPATIAL INPUT · BUILDING FOOTPRINTS
              </div>

              <h2
                style={{
                  fontSize: "30px",
                  margin: "15px 0 10px",
                }}
              >
                Upload building footprints
              </h2>

              <p
                style={{
                  color: "#777",
                  lineHeight: 1.7,
                  maxWidth: "720px",
                }}
              >
                Provide building polygon geometries to identify
                individual buildings and their geographic locations.
                You can upload a standard GeoJSON file or an original
                xBD label JSON file containing geographic WKT polygons.
              </p>

              {/* PREPARED DISASTER DATASET SELECTOR */}
              <div
                style={{
                  marginTop: "25px",
                  padding: "22px",
                  border: "1px solid #d9e4f2",
                  borderRadius: "16px",
                  background: "#f7faff",
                }}
              >
                <div className="section-eyebrow">
                  VERIFIED MULTI-DISASTER DATASET
                </div>

                <h3 style={{ margin: "10px 0 8px" }}>
                  Select a prepared satellite scene
                </h3>

                <p style={{ color: "#777", fontSize: "13px", lineHeight: 1.6 }}>
                  Choose one of the four prepared disaster events and a scene.
                  Required modalities and eligible building footprints are loaded
                  automatically for the selected model.
                </p>

                <div
                  style={{
                    display: "grid",
                    gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))",
                    gap: "12px",
                    marginTop: "18px",
                  }}
                >
                  <select
                    value={selectedDisaster}
                    onChange={(event) =>
                      handleDatasetDisasterChange(event.target.value)
                    }
                    disabled={datasetLoading}
                    style={{
                      width: "100%",
                      padding: "13px",
                      border: "1px solid #ccc",
                      borderRadius: "9px",
                      background: "#fff",
                    }}
                  >
                    <option value="">Select disaster event</option>
                    {datasetEvents.map((event) => (
                      <option key={event.disaster} value={event.disaster}>
                        {event.label} ({event.scene_count} scenes)
                      </option>
                    ))}
                  </select>

                  <select
                    value={selectedDatasetScene}
                    onChange={(event) =>
                      setSelectedDatasetScene(event.target.value)
                    }
                    disabled={!selectedDisaster || datasetLoading}
                    style={{
                      width: "100%",
                      padding: "13px",
                      border: "1px solid #ccc",
                      borderRadius: "9px",
                      background: "#fff",
                    }}
                  >
                    <option value="">Select scene</option>
                    {datasetScenes.map((scene) => (
                      <option key={scene.unit_id} value={scene.unit_id}>
                        {scene.unit_id} ({scene.building_count} buildings)
                      </option>
                    ))}
                  </select>
                </div>

                <button
                  className="primary-button"
                  onClick={loadPreparedScene}
                  disabled={
                    datasetLoading ||
                    !selectedModel?.name ||
                    !selectedDisaster ||
                    !selectedDatasetScene
                  }
                  style={{
                    border: "none",
                    cursor: datasetLoading ? "wait" : "pointer",
                    justifyContent: "center",
                    width: "100%",
                    marginTop: "15px",
                    opacity:
                      datasetLoading ||
                      !selectedModel?.name ||
                      !selectedDisaster ||
                      !selectedDatasetScene
                        ? 0.55
                        : 1,
                  }}
                >
                  {datasetLoading ? "Loading prepared scene..." : "Load Prepared Scene"}
                  {!datasetLoading && <ArrowRight size={16} />}
                </button>

                {datasetError && (
                  <div
                    style={{
                      marginTop: "14px",
                      padding: "12px",
                      borderRadius: "9px",
                      background: "#fff0f0",
                      color: "#c62828",
                      fontSize: "13px",
                    }}
                  >
                    {datasetError}
                  </div>
                )}
              </div>

              <div
                style={{
                  marginTop: "28px",
                  marginBottom: "18px",
                  color: "#777",
                  fontSize: "12px",
                  fontWeight: 600,
                  letterSpacing: "1px",
                }}
              >
                OR USE MANUAL SATELLITE AND FOOTPRINT UPLOAD
              </div>

              <div
                style={{
                  display: "grid",
                  gridTemplateColumns:
                    "repeat(auto-fit, minmax(240px, 1fr))",
                  gap: "15px",
                  marginTop: "25px",
                }}
              >
                <div
                  style={{
                    padding: "20px",
                    background: "#f5f5f7",
                    borderRadius: "16px",
                  }}
                >
                  <FileJson size={27} color="#0071e3" />

                  <h3 style={{ margin: "13px 0 6px" }}>
                    Standard GeoJSON
                  </h3>

                  <p
                    style={{
                      color: "#777",
                      fontSize: "13px",
                      lineHeight: 1.6,
                      margin: 0,
                    }}
                  >
                    FeatureCollection containing Polygon or
                    MultiPolygon geometries.
                  </p>
                </div>

                <div
                  style={{
                    padding: "20px",
                    background: "#f5f5f7",
                    borderRadius: "16px",
                  }}
                >
                  <MapPin size={27} color="#0071e3" />

                  <h3 style={{ margin: "13px 0 6px" }}>
                    Original xBD labels
                  </h3>

                  <p
                    style={{
                      color: "#777",
                      fontSize: "13px",
                      lineHeight: 1.6,
                      margin: 0,
                    }}
                  >
                    JSON files containing geographic polygons
                    in the features.lng_lat WKT structure.
                  </p>
                </div>
              </div>

              <div
                style={{
                  marginTop: "22px",
                  padding: "22px",
                  border: "1px dashed #c9c9c9",
                  borderRadius: "16px",
                  background: "#fafafa",
                  textAlign: "center",
                }}
              >
                <FileJson size={32} color="#777" />

                <p
                  style={{
                    fontSize: "14px",
                    color: "#555",
                    margin: "12px 0",
                    overflowWrap: "anywhere",
                  }}
                >
                  {footprintFile
                    ? footprintFile.name
                    : "Choose a building footprint file"}
                </p>

                <div
                  style={{
                    color: "#888",
                    fontSize: "12px",
                    marginBottom: "12px",
                  }}
                >
                  Accepted formats: .geojson / .json
                </div>

                <input
                  type="file"
                  accept=".geojson,.json,application/geo+json,application/json"
                  onChange={(event) => {
                    const selectedFile = event.target.files?.[0];

                    if (selectedFile) {
                      handleFootprintSelection(selectedFile);
                    }

                    event.target.value = "";
                  }}
                  style={{
                    width: "100%",
                    maxWidth: "400px",
                    fontSize: "12px",
                  }}
                />
              </div>

              {footprintFile && (
                <button
                  className="primary-button"
                  disabled={footprintInspecting}
                  onClick={inspectFootprints}
                  style={{
                    border: "none",
                    cursor: footprintInspecting ? "wait" : "pointer",
                    justifyContent: "center",
                    width: "100%",
                    marginTop: "18px",
                    opacity: footprintInspecting ? 0.6 : 1,
                  }}
                >
                  {footprintInspecting
                    ? "Inspecting building footprints..."
                    : "Inspect Building Footprints"}

                  {!footprintInspecting && <ArrowRight size={16} />}
                </button>
              )}

              {footprintError && (
                <div
                  style={{
                    marginTop: "18px",
                    padding: "14px",
                    borderRadius: "10px",
                    background: "#fff0f0",
                    color: "#c62828",
                    fontSize: "13px",
                    lineHeight: 1.6,
                  }}
                >
                  {footprintError}
                </div>
              )}

              {footprintResult && (
                <div
                  style={{
                    marginTop: "25px",
                    paddingTop: "22px",
                    borderTop: "1px solid #eee",
                  }}
                >
                  <div
                    style={{
                      display: "flex",
                      alignItems: "center",
                      gap: "8px",
                      color: "#16834a",
                      fontSize: "14px",
                      fontWeight: 600,
                    }}
                  >
                    <Activity size={17} />
                    Footprint inspection successful
                  </div>

                  <h3
                    style={{
                      fontSize: "23px",
                      margin: "18px 0",
                    }}
                  >
                    {footprintResult.building_count} building
                    {footprintResult.building_count === 1 ? "" : "s"} found
                  </h3>

                  <div style={{ marginTop: "15px" }}>
                    {[
                      ["Filename", footprintResult.filename],
                      ["Source format", footprintResult.source_format || "xBD / GeoJSON"],
                      [
                        "Coordinate reference",
                        footprintResult.coordinate_reference || "Not reported",
                      ],
                      [
                        "Geometry types",
                        footprintResult.geometry_types?.join(", ") || "Not reported",
                      ],
                    ].map(([label, value]) => (
                      <div
                        key={label}
                        style={{
                          display: "flex",
                          justifyContent: "space-between",
                          gap: "12px",
                          padding: "10px 0",
                          borderBottom: "1px solid #f0f0f0",
                          fontSize: "13px",
                        }}
                      >
                        <span style={{ color: "#888" }}>{label}</span>

                        <strong
                          style={{
                            textAlign: "right",
                            overflowWrap: "anywhere",
                          }}
                        >
                          {String(value ?? "Unavailable")}
                        </strong>
                      </div>
                    ))}
                  </div>

                  {footprintResult.geographic_bounds && (
                    <div style={{ marginTop: "20px" }}>
                      <div className="section-eyebrow">
                        GEOGRAPHIC BOUNDS
                      </div>

                      <p
                        style={{
                          fontSize: "13px",
                          color: "#666",
                          lineHeight: 1.9,
                          overflowWrap: "anywhere",
                        }}
                      >
                        West: {footprintResult.geographic_bounds.west}
                        <br />
                        South: {footprintResult.geographic_bounds.south}
                        <br />
                        East: {footprintResult.geographic_bounds.east}
                        <br />
                        North: {footprintResult.geographic_bounds.north}
                      </p>
                    </div>
                  )}

                  <p
                    style={{
                      marginTop: "15px",
                      color: "#777",
                      fontSize: "12px",
                      lineHeight: 1.7,
                    }}
                  >
                    Footprint geometry is used for building localization.
                    Damage categories will come from the selected trained
                    model, not from the source label file.
                  </p>

                  {/* ACTUAL INTERACTIVE POLYGON MAP */}

                  <FootprintMap
  key={uploadSessionId}
  result={footprintResult}
  modelName={selectedModel?.name}
  sessionId={uploadSessionId}
/>
                </div>
              )}
            </section>

            {/* INSPECTION PROGRESS */}

            <div
              style={{
                marginTop: "40px",
                padding: "25px",
                background: "#f5f5f7",
                borderRadius: "20px",
              }}
            >
              <div className="section-eyebrow">
                SCENE INSPECTION STATUS
              </div>

              <h2 style={{ fontSize: "25px", margin: "12px 0" }}>
                {inspectedCount} of {scenes.length} scenes inspected
              </h2>

              <div
                style={{
                  height: "7px",
                  borderRadius: "10px",
                  background: "#dedee2",
                  overflow: "hidden",
                  marginTop: "18px",
                }}
              >
                <div
                  style={{
                    width: `${(inspectedCount / scenes.length) * 100}%`,
                    height: "100%",
                    background: "#0071e3",
                    borderRadius: "10px",
                    transition: "width 0.3s ease",
                  }}
                />
              </div>

              <p
                style={{
                  color: "#777",
                  fontSize: "13px",
                  marginTop: "15px",
                }}
              >
                {allScenesInspected
                  ? "All required scenes have been inspected successfully."
                  : "Upload and inspect each required scene to complete this stage."}
              </p>
            </div>

            {/* NEXT PROCESSING STAGE */}

            <div
              style={{
                marginTop: "35px",
                padding: "25px",
                background: "#f5f5f7",
                borderRadius: "20px",
              }}
            >
              <div className="section-eyebrow">
                NEXT PROCESSING STAGE
              </div>

              <h2 style={{ fontSize: "26px", margin: "12px 0" }}>
                Building footprint extraction
              </h2>

              <p style={{ color: "#777", lineHeight: 1.7 }}>
                Uploaded footprints provide building geometry and
                geographic locations. The next stage will align these
                polygons with the satellite observations, extract paired
                building-centred crops, and prepare them for the selected
                trained model.
              </p>

              <p style={{ color: "#888", fontSize: "13px" }}>
                Geospatial alignment, automatic building detection,
                crop extraction, and model inference are separate
                processing stages and are not performed by this upload
                interface yet.
              </p>
            </div>
          </section>
        </main>

        <footer className="site-footer">
          <div className="footer-brand">
            <Satellite size={18} /> TerraVision
          </div>
          <span>Optical, SAR & Building Footprint Inspection</span>
          <span>Research workspace · 2026</span>
        </footer>
      </div>
    );
  }

  // =====================================================
  // EXPERIMENTAL DESIGN PAGE
  // =====================================================

  if (currentPage === "design") {
    return (
      <div className="website">
        <nav className="navbar">
          <a className="nav-brand" href="#" onClick={goHome}>
            <Satellite size={21} />
            <span>TerraVision</span>
          </a>

          <div className="nav-links">
            <a href="#" onClick={goHome}>Home</a>
            <a href="#" onClick={goToModels}>Models</a>
            <a href="#workflow">Workflow</a>
          </div>
        </nav>

        <main>
          <section style={{ padding: "90px 8%" }}>
            <button
              onClick={goToModels}
              style={{
                display: "flex",
                alignItems: "center",
                gap: "6px",
                border: "none",
                background: "none",
                color: "#0071e3",
                cursor: "pointer",
                marginBottom: "45px",
              }}
            >
              <ChevronLeft size={17} />
              Back to models
            </button>

            <div className="section-eyebrow">
              EXPERIMENTAL FRAMEWORK
            </div>

            <h1
              style={{
                fontSize: "clamp(42px, 6vw, 72px)",
                letterSpacing: "-3px",
                lineHeight: 1.05,
              }}
            >
              Learning under
              <br />
              missing modalities.
            </h1>

            <p
              style={{
                maxWidth: "700px",
                color: "#777",
                lineHeight: 1.8,
              }}
            >
              The experimental framework investigates how multimodal
              knowledge can be transferred to individual modality
              students for building damage assessment.
            </p>

            <section
              id="workflow"
              style={{
                marginTop: "55px",
                padding: "30px",
                background: "#f5f5f7",
                borderRadius: "24px",
              }}
            >
              <div className="section-eyebrow">
                EXPERIMENTAL WORKFLOW
              </div>

              <div
                style={{
                  display: "grid",
                  gridTemplateColumns:
                    "repeat(auto-fit, minmax(200px, 1fr))",
                  gap: "15px",
                  marginTop: "25px",
                }}
              >
                {[
                  {
                    title: "Paired observations",
                    text: "Pre- and post-disaster optical and SAR imagery.",
                    icon: Image,
                  },
                  {
                    title: "Multimodal teacher",
                    text: "M3 learns from complementary observations.",
                    icon: BrainCircuit,
                  },
                  {
                    title: "Knowledge transfer",
                    text: "Teacher supervision guides modality-specific students.",
                    icon: Network,
                  },
                  {
                    title: "Damage assessment",
                    text: "Four-class building damage classification.",
                    icon: Activity,
                  },
                ].map((step, index) => {
                  const Icon = step.icon;

                  return (
                    <div
                      key={step.title}
                      style={{
                        background: "#fff",
                        padding: "22px",
                        borderRadius: "18px",
                      }}
                    >
                      <div className="section-eyebrow">
                        STEP 0{index + 1}
                      </div>

                      <Icon size={28} style={{ margin: "20px 0" }} />

                      <h3>{step.title}</h3>

                      <p style={{ color: "#777", lineHeight: 1.6 }}>
                        {step.text}
                      </p>
                    </div>
                  );
                })}
              </div>
            </section>

            <h2 style={{ fontSize: "34px", marginTop: "65px" }}>
              Teacher–student relationships
            </h2>

            <div
              style={{
                display: "grid",
                gridTemplateColumns:
                  "repeat(auto-fit, minmax(230px, 1fr))",
                gap: "18px",
                marginTop: "25px",
              }}
            >
              <div
                style={{
                  padding: "25px",
                  border: "1px solid #eee",
                  borderRadius: "20px",
                }}
              >
                <BrainCircuit size={30} />
                <h3>M3 · Teacher</h3>
                <p style={{ color: "#777", lineHeight: 1.7 }}>
                  Multimodal optical and SAR teacher architecture.
                </p>
              </div>

              <div
                style={{
                  padding: "25px",
                  border: "1px solid #eee",
                  borderRadius: "20px",
                }}
              >
                <Satellite size={30} />
                <h3>M4 · Optical student</h3>
                <p style={{ color: "#777", lineHeight: 1.7 }}>
                  Learns from M3 optical-only optical logits.
                </p>
              </div>

              <div
                style={{
                  padding: "25px",
                  border: "1px solid #eee",
                  borderRadius: "20px",
                }}
              >
                <Layers3 size={30} />
                <h3>M5 · SAR student</h3>
                <p style={{ color: "#777", lineHeight: 1.7 }}>
                  Learns from M3 full multimodal fused logits.
                </p>
              </div>
            </div>

            <h2 style={{ fontSize: "34px", marginTop: "65px" }}>
              Damage classification
            </h2>

            <div
              style={{
                display: "grid",
                gridTemplateColumns:
                  "repeat(auto-fit, minmax(160px, 1fr))",
                gap: "15px",
                marginTop: "25px",
              }}
            >
              {[
                ["Class 0", "No damage"],
                ["Class 1", "Minor damage"],
                ["Class 2", "Major damage"],
                ["Class 3", "Destroyed"],
              ].map(([label, description]) => (
                <div
                  key={label}
                  style={{
                    background: "#f5f5f7",
                    borderRadius: "16px",
                    padding: "20px",
                  }}
                >
                  <div className="section-eyebrow">{label}</div>
                  <h3>{description}</h3>
                </div>
              ))}
            </div>

            <div style={{ marginTop: "65px" }}>
              <div className="section-eyebrow">
                NEXT RESEARCH INTERFACE
              </div>

              <h2 style={{ fontSize: "34px" }}>
                From experiment to visualization.
              </h2>

              <p
                style={{
                  color: "#777",
                  lineHeight: 1.8,
                  maxWidth: "650px",
                }}
              >
                The next interface will visualize uploaded pre- and
                post-disaster imagery, individual building footprints,
                geographic coordinates, and predicted damage categories.
              </p>

              <button
                className="primary-button"
                onClick={goToModels}
                style={{
                  border: "none",
                  cursor: "pointer",
                  marginTop: "15px",
                }}
              >
                Explore models <ArrowRight size={16} />
              </button>
            </div>
          </section>
        </main>

        <footer className="site-footer">
          <div className="footer-brand">
            <Satellite size={18} /> TerraVision
          </div>
          <span>Experimental Design & Visualization</span>
          <span>Research workspace · 2026</span>
        </footer>
      </div>
    );
  }

  // =====================================================
  // HOME PAGE
  // =====================================================

  return (
    <div className="website">
      <nav className="navbar">
        <a className="nav-brand" href="#home">
          <Satellite size={21} strokeWidth={1.8} />
          <span>TerraVision</span>
        </a>

        <div className="nav-links">
          <a href="#research">Research</a>
          <a href="#models" onClick={goToModels}>Models</a>
          <a href="#experiments" onClick={goToDesign}>
            Experiments
          </a>
          <a href="#about">About</a>
        </div>

        <a
          className="nav-action"
          href="#models"
          onClick={goToModels}
        >
          Explore <ArrowUpRight size={15} />
        </a>

        <button className="mobile-menu" aria-label="Menu">
          <Menu size={22} />
        </button>
      </nav>

      <main>
        <section className="hero" id="home">
          <div className="hero-eyebrow">
            <span className="eyebrow-dot" />
            EARTH OBSERVATION · ARTIFICIAL INTELLIGENCE
          </div>

          <h1>
            Seeing beyond
            <br />
            <span>the surface.</span>
          </h1>

          <p className="hero-description">
            Advancing building damage assessment through multimodal
            satellite imagery and knowledge distillation.
          </p>

          <div className="hero-actions">
            <a className="primary-button" href="#research">
              Explore the research <ArrowRight size={17} />
            </a>

            <a
              className="secondary-link"
              href="#models"
              onClick={goToModels}
            >
              Discover the models
            </a>
          </div>

          <div className="hero-visual">
            <div className="earth-grid" />

            <div className="visual-content">
              <div className="visual-label">
                MULTIMODAL EARTH OBSERVATION
              </div>

              <div className="visual-title">
                Optical <span>+</span> SAR
              </div>

              <div className="visual-subtitle">
                Two perspectives. One intelligent assessment.
              </div>

              <div className="visual-coordinates">
                REMOTE SENSING · BUILDING DAMAGE ANALYSIS
              </div>
            </div>

            <div className="visual-orbit orbit-one" />
            <div className="visual-orbit orbit-two" />
          </div>

          <div className="hero-caption">
            <span>RESEARCH PROJECT · 2026</span>
            <span>KD2 + KD3 EXPERIMENTS</span>
          </div>
        </section>

        <section className="intro-section" id="research">
          <div className="section-eyebrow">THE RESEARCH</div>

          <h2>
            When one modality
            <br />
            is not enough.
          </h2>

          <p>
            Satellite-based building damage assessment can be challenging
            when optical or Synthetic Aperture Radar data is unavailable.
            This research investigates how knowledge distillation can
            transfer multimodal knowledge into models that operate with
            limited observations.
          </p>
        </section>

        <section className="feature-section">
          <div className="feature-card feature-dark">
            <div className="feature-copy">
              <div className="section-eyebrow light-eyebrow">
                01 · MULTIMODAL LEARNING
              </div>

              <h2>
                Two modalities.
                <br />
                A richer picture.
              </h2>

              <p>
                Combining optical imagery and SAR observations to
                understand structural changes after disasters.
              </p>
            </div>

            <div className="modality-visual">
              <div className="modality-box">
                <Satellite size={30} />
                <span>OPTICAL</span>
              </div>

              <div className="plus-sign">+</div>

              <div className="modality-box">
                <Layers3 size={30} />
                <span>SAR</span>
              </div>
            </div>
          </div>

          <div className="feature-card feature-light">
            <div className="section-eyebrow">
              02 · KNOWLEDGE DISTILLATION
            </div>

            <h2>
              Learn from
              <br />
              a stronger teacher.
            </h2>

            <p>
              Exploring how a multimodal teacher can transfer useful
              representations to modality-specific student models.
            </p>

            <div className="distillation-visual">
              <div className="network-node teacher-node">
                <BrainCircuit size={27} />
                <span>TEACHER</span>
              </div>

              <ArrowRight size={25} />

              <div className="network-node student-node">
                <Activity size={27} />
                <span>STUDENT</span>
              </div>
            </div>
          </div>
        </section>

        <section className="closing-section" id="about">
          <div className="section-eyebrow">BEYOND THE EXPERIMENT</div>

          <h2>
            Intelligence for
            <br />
            a changing world.
          </h2>

          <p>
            Exploring AI for environmental observation studies,
            disaster understanding, and resilient infrastructure.
          </p>

          <a href="#home" className="primary-button">
            Back to top <ArrowUpRight size={17} />
          </a>
        </section>
      </main>

      <footer className="site-footer">
        <div className="footer-brand">
          <Satellite size={18} /> TerraVision
        </div>
        <span>Building Damage Assessment Research</span>
        <span>Research workspace · 2026</span>
      </footer>
    </div>
  );
}

export default App;
