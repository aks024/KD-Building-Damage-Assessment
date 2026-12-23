import gc
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader

from models.m2_sar import M2SARSiameseVMamba
from models.m3_multimodal_teacher import build_m3_teacher
from scripts.kd3_dataset_shared import KD3SARSharedNormDataset
from scripts.kd3_multimodal_dataset import KD3MultimodalDataset


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.mps.manual_seed(seed)


def optimizer_state_to_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {
            key: optimizer_state_to_cpu(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [optimizer_state_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(optimizer_state_to_cpu(item) for item in value)
    return value


def atomic_save(payload, destination):
    destination = Path(destination)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(destination)


def atomic_json_save(payload, destination):
    destination = Path(destination)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2))
    temporary.replace(destination)


class WeightedCrossEntropyLoss(nn.Module):
    def __init__(self, class_weights):
        super().__init__()
        self.register_buffer(
            "alpha",
            torch.tensor(class_weights, dtype=torch.float32),
        )

    def forward(self, logits, targets):
        log_probs = torch.log_softmax(logits, dim=1)
        log_pt = log_probs.gather(
            1, targets.unsqueeze(1)
        ).squeeze(1)
        losses = -self.alpha[targets] * log_pt
        return losses.mean()


def make_optimizer(model, config):
    decay, no_decay = [], []

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue

        if (
            parameter.ndim <= 1
            or name.endswith(".bias")
            or any(
                key in name.lower()
                for key in ("norm", "ln", "bn")
            )
        ):
            no_decay.append(parameter)
        else:
            decay.append(parameter)

    return torch.optim.AdamW(
        [
            {
                "params": decay,
                "weight_decay": config["weight_decay"],
            },
            {
                "params": no_decay,
                "weight_decay": 0.0,
            },
        ],
        lr=config["learning_rate"],
    )


def validate_config(config):
    if config.get("experiment") != "M5_SAR_KD_V5":
        raise ValueError("Unexpected M5 V5 experiment identifier.")

    if config.get("output_dir") != "results/M5_sar_KD_v5":
        raise ValueError("Unexpected M5 V5 output directory.")

    if config.get("test_data_access") is not False:
        raise RuntimeError("M5 V5 must not access the test split.")

    if config["device"] != "mps":
        raise ValueError("M5 is configured for Apple MPS.")

    if config["precision"] != "fp32":
        raise ValueError("M5 supports FP32 only.")

    if config["memory_format"] != "contiguous":
        raise ValueError("M5 requires contiguous tensors.")

    if config["model"]["name"] != "M2SARSiameseVMamba":
        raise ValueError("Unexpected M5 student architecture.")

    if config["model"]["num_classes"] != 4:
        raise ValueError("M5 requires four damage classes.")

    if config["model"]["input_channels"] != 2:
        raise ValueError("M5 requires two SAR channels.")

    if config["model"]["input_size"] != 32:
        raise ValueError("M5 requires 32x32 SAR inputs.")

    if config["model"]["feature_dim"] != 768:
        raise ValueError("Unexpected M2 feature dimension.")

    if config["model"]["fusion_dim"] != 2304:
        raise ValueError("Unexpected M2 fusion dimension.")

    teacher = config["teacher"]

    if teacher["architecture"] != "M3_SwinLarge_VMambaSmall":
        raise ValueError("Unexpected M3 teacher architecture.")

    if teacher["checkpoint_epoch"] != 12:
        raise ValueError("M5 requires the approved M3 epoch-12 checkpoint.")

    if teacher["pathway"] != "full_multimodal":
        raise ValueError("M5 requires the full multimodal teacher pathway.")

    if teacher["logits"] != "fused_logits":
        raise ValueError("M5 requires fused_logits as its teacher target.")

    if teacher["frozen"] is not True:
        raise ValueError("M5 teacher must be frozen.")

    if config["loss"]["damage"] != "WeightedCrossEntropyLoss":
        raise ValueError("Unexpected M5 supervised loss.")

    if config["loss"]["distillation"] != "ReliabilityWeightedClassBalancedKL":
        raise ValueError("Unexpected M5 V5 distillation loss.")

    if config["loss"]["kl_reduction"] != "per_sample_weighted_mean":
        raise ValueError("M5 V5 requires per-sample weighted KL.")

    if config["loss"]["reliability_source"] != "M3_training_true_class_probability":
        raise ValueError("Unexpected teacher reliability source.")

    if config["loss"]["reliability_normalization"] != "training_class_mean":
        raise ValueError("Unexpected reliability normalization.")

    if config["loss"]["reliability_temperature"] != 1.0:
        raise ValueError("Reliability temperature must be 1.0.")

    if config["loss"]["reliability_formula"] != "N/(4*N_class) * q_i/mean_q_class":
        raise ValueError("Unexpected reliability weighting formula.")

    expected_cache_files = {
        "reuse_train_logits": "results/m3_train_teacher_diagnostic/teacher_logits.npy",
        "reuse_train_sample_ids": "results/m3_train_teacher_diagnostic/sample_ids.npy",
        "reuse_train_labels": "results/m3_train_teacher_diagnostic/labels.npy",
    }

    for key, expected in expected_cache_files.items():
        if config["teacher"].get(key) != expected:
            raise ValueError(f"Unexpected training cache path: {key}")

    if config["loss"]["temperature"] != 2.0:
        raise ValueError("M5 temperature must be 2.0.")

    if config["loss"]["kd_weight"] != 0.2:
        raise ValueError("M5 V3 KD coefficient must be 0.2.")

    weights = config["loss"]["class_weights"]

    if (
        len(weights) != 4
        or any(not isinstance(w, (int, float)) or w <= 0 for w in weights)
    ):
        raise ValueError("M5 requires four positive class weights.")

    if config["max_epochs"] != 50:
        raise ValueError("M5 maximum epochs must be 50.")

    if config["early_stopping"]["patience"] != 10:
        raise ValueError("M5 V3 early-stopping patience must be 10.")

    scheduler = config["scheduler"]

    if scheduler["name"] != "ReduceLROnPlateau":
        raise ValueError("M5 V3 requires ReduceLROnPlateau.")
    if scheduler["mode"] != "max":
        raise ValueError("M5 V3 scheduler mode must be max.")
    if scheduler["factor"] != 0.5:
        raise ValueError("M5 V3 scheduler factor must be 0.5.")
    if scheduler["patience"] != 3:
        raise ValueError("M5 V3 scheduler patience must be 3.")
    if scheduler["threshold"] != 0.003:
        raise ValueError("M5 V3 scheduler threshold must be 0.003.")
    if scheduler["threshold_mode"] != "abs":
        raise ValueError("M5 V3 scheduler threshold mode must be abs.")
    if scheduler["min_lr"] != 0.000001:
        raise ValueError("M5 V3 scheduler minimum LR must be 1e-6.")

    if config["checkpoint_selection"]["metric"] != "damaged_class_macro_f1":
        raise ValueError("M5 must select checkpoints by damaged-class macro-F1.")

    if config["checkpoint_selection"]["mode"] != "max":
        raise ValueError("M5 checkpoint selection mode must be max.")

    if config["batch_size"] != 16:
        raise ValueError("M5 batch size must be 16.")

    if config["teacher"]["cache_num_workers"] != 0:
        raise ValueError("M5 teacher cache must use zero workers.")

    if config["teacher"]["cache_batch_size"] != 4:
        raise ValueError("M5 teacher cache batch size must be four.")


def validate_unique_sample_ids(dataset, name):
    sample_ids = dataset.df["sample_id"].tolist()

    if len(sample_ids) != len(set(sample_ids)):
        raise RuntimeError(
            f"Duplicate sample IDs found in {name} dataset."
        )

    return set(sample_ids)


def load_training_teacher_cache(dataset, teacher_cfg, device):
    """Load and strictly validate the existing M3 training-logit cache."""

    logits_path = ROOT / teacher_cfg["reuse_train_logits"]
    ids_path = ROOT / teacher_cfg["reuse_train_sample_ids"]
    labels_path = ROOT / teacher_cfg["reuse_train_labels"]

    for path in (logits_path, ids_path, labels_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    logits = np.load(logits_path, allow_pickle=False)
    sample_ids = np.load(ids_path, allow_pickle=False)
    labels = np.load(labels_path, allow_pickle=False)

    expected_ids = dataset.df["sample_id"].astype(str).to_numpy()
    expected_labels = dataset.df["damage_id"].to_numpy(dtype=np.int64)

    if logits.shape != (len(dataset), 4):
        raise RuntimeError(f"Training teacher-logit shape mismatch: {logits.shape}")

    if sample_ids.shape != (len(dataset),):
        raise RuntimeError("Training cache sample-ID shape mismatch.")

    if labels.shape != (len(dataset),):
        raise RuntimeError("Training cache label shape mismatch.")

    if not np.isfinite(logits).all():
        raise RuntimeError("Training teacher cache contains non-finite logits.")

    sample_ids = sample_ids.astype(str)

    if len(set(sample_ids.tolist())) != len(sample_ids):
        raise RuntimeError("Duplicate IDs in training teacher cache.")

    if not np.array_equal(sample_ids, expected_ids):
        raise RuntimeError(
            "Training cache sample IDs do not exactly match training dataset order."
        )

    if not np.array_equal(labels, expected_labels):
        raise RuntimeError(
            "Training cache labels do not exactly match training dataset labels."
        )

    if np.any(labels < 0) or np.any(labels >= 4):
        raise RuntimeError("Training labels must be in the range 0-3.")

    counts = np.bincount(labels, minlength=4)

    if np.any(counts == 0):
        raise RuntimeError("At least one training class has zero samples.")

    probabilities = torch.softmax(
        torch.from_numpy(logits).float(), dim=1
    ).numpy()

    true_class_probability = probabilities[
        np.arange(len(labels)), labels
    ]

    class_mean_probability = np.array([
        true_class_probability[labels == class_id].mean()
        for class_id in range(4)
    ], dtype=np.float64)

    if (
        not np.isfinite(class_mean_probability).all()
        or np.any(class_mean_probability <= 0)
    ):
        raise RuntimeError("Invalid class-wise teacher reliability means.")

    sample_weights = (
        len(labels)
        / (4.0 * counts[labels])
        * true_class_probability
        / class_mean_probability[labels]
    )

    if not np.isfinite(sample_weights).all() or np.any(sample_weights <= 0):
        raise RuntimeError("Invalid reliability sample weights.")

    cache = {
        sample_id: torch.from_numpy(logit.copy())
        for sample_id, logit in zip(sample_ids.tolist(), logits)
    }

    reliability = {
        "class_order": ["no_damage", "minor", "major", "destroyed"],
        "training_class_counts": counts.tolist(),
        "class_mean_true_probability": class_mean_probability.tolist(),
        "mean_sample_weight": float(sample_weights.mean()),
        "min_sample_weight": float(sample_weights.min()),
        "max_sample_weight": float(sample_weights.max()),
        "training_samples": int(len(labels)),
        "source_logits": str(logits_path.relative_to(ROOT)),
        "source_sample_ids": str(ids_path.relative_to(ROOT)),
        "source_labels": str(labels_path.relative_to(ROOT)),
        "reliability_temperature": 1.0,
    }

    print("\\nTraining teacher cache verified.", flush=True)
    print("Class counts:", counts.tolist(), flush=True)
    print(
        "Class mean teacher true-class probabilities:",
        class_mean_probability.tolist(),
        flush=True,
    )
    print(
        "Sample-weight range:",
        float(sample_weights.min()),
        "to",
        float(sample_weights.max()),
        flush=True,
    )

    return cache, reliability


def cache_teacher_logits(dataset, teacher, device, batch_size, num_workers):
    """Cache full-multimodal M3 fused logits by sample_id."""

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
        pin_memory=False,
    )

    cache = {}
    teacher.eval()

    with torch.inference_mode():
        for step, batch in enumerate(loader, start=1):
            optical_pre = batch["optical_pre"].to(device)
            optical_post = batch["optical_post"].to(device)
            sar_pre = batch["sar_pre"].to(device)
            sar_post = batch["sar_post"].to(device)

            size = optical_pre.shape[0]

            optical_mask = torch.ones(
                size, dtype=torch.bool, device=device
            )
            sar_mask = torch.ones(
                size, dtype=torch.bool, device=device
            )

            output = teacher(
                pre_optical=optical_pre,
                post_optical=optical_post,
                pre_sar=sar_pre,
                post_sar=sar_post,
                optical_mask=optical_mask,
                sar_mask=sar_mask,
            )

            logits = output["fused_logits"].detach().float().cpu()

            if logits.shape != (size, 4):
                raise RuntimeError(
                    f"Unexpected teacher logits shape: {tuple(logits.shape)}"
                )

            if not torch.isfinite(logits).all():
                raise RuntimeError(
                    f"Non-finite teacher logits at cache batch {step}."
                )

            for sample_id, logit in zip(batch["sample_id"], logits):
                if sample_id in cache:
                    raise RuntimeError(
                        f"Duplicate sample_id in teacher cache: {sample_id}"
                    )

                cache[sample_id] = logit.clone()

            if step % 100 == 0 or step == len(loader):
                print(
                    f"  Teacher cache: {len(cache)}/{len(dataset)}",
                    flush=True,
                )

    if len(cache) != len(dataset):
        raise RuntimeError(
            f"Teacher cache size mismatch: {len(cache)} vs {len(dataset)}"
        )

    return cache


def calculate_metrics(labels, predictions):
    return {
        "samples": int(len(labels)),
        "accuracy": float(
            accuracy_score(labels, predictions)
        ),
        "four_class_macro_f1": float(
            f1_score(
                labels,
                predictions,
                labels=[0, 1, 2, 3],
                average="macro",
                zero_division=0,
            )
        ),
        "damaged_class_macro_f1": float(
            f1_score(
                labels,
                predictions,
                labels=[1, 2, 3],
                average="macro",
                zero_division=0,
            )
        ),
        "per_class_precision": precision_score(
            labels,
            predictions,
            labels=[0, 1, 2, 3],
            average=None,
            zero_division=0,
        ).tolist(),
        "per_class_recall": recall_score(
            labels,
            predictions,
            labels=[0, 1, 2, 3],
            average=None,
            zero_division=0,
        ).tolist(),
        "confusion_matrix": confusion_matrix(
            labels,
            predictions,
            labels=[0, 1, 2, 3],
        ).tolist(),
    }


def reliability_weighted_kd_loss(
    student_logits,
    teacher_logits,
    labels,
    temperature,
    reliability,
):
    """Reliability-weighted, class-balanced per-sample KD."""

    class_counts = torch.as_tensor(
        reliability["training_class_counts"],
        dtype=torch.float32,
        device=student_logits.device,
    )

    class_mean_q = torch.as_tensor(
        reliability["class_mean_true_probability"],
        dtype=torch.float32,
        device=student_logits.device,
    )

    per_sample_kl = F.kl_div(
        F.log_softmax(student_logits / temperature, dim=1),
        F.softmax(teacher_logits / temperature, dim=1),
        reduction="none",
    ).sum(dim=1) * (temperature ** 2)

    true_class_probability = F.softmax(
        teacher_logits.float(), dim=1
    ).gather(1, labels.unsqueeze(1)).squeeze(1)

    normalized_reliability = (
        true_class_probability / class_mean_q[labels]
    )

    sample_weights = (
        sum(reliability["training_class_counts"])
        / (4.0 * class_counts[labels])
        * normalized_reliability
    )

    return (sample_weights * per_sample_kl).mean()


def validation_reliability_kd_loss(
    all_labels,
    all_teacher_logits,
    all_student_logits,
    temperature,
    reliability,
):
    """Calculate equal-class validation KD using training reliability means."""

    device = all_student_logits.device

    labels = all_labels.to(device)
    teacher_logits = all_teacher_logits.to(device)
    student_logits = all_student_logits.to(device)

    class_mean_q = torch.as_tensor(
        reliability["class_mean_true_probability"],
        dtype=torch.float32,
        device=device,
    )

    per_sample_kl = F.kl_div(
        F.log_softmax(student_logits / temperature, dim=1),
        F.softmax(teacher_logits / temperature, dim=1),
        reduction="none",
    ).sum(dim=1) * (temperature ** 2)

    true_class_probability = F.softmax(
        teacher_logits.float(), dim=1
    ).gather(1, labels.unsqueeze(1)).squeeze(1)

    normalized_reliability = (
        true_class_probability / class_mean_q[labels]
    )

    class_losses = []

    for class_id in range(4):
        mask = labels == class_id

        if not mask.any():
            raise RuntimeError(
                f"Validation split contains no samples for class {class_id}."
            )

        class_losses.append(
            (normalized_reliability[mask] * per_sample_kl[mask]).mean()
        )

    return torch.stack(class_losses).mean()


def evaluate(
    model,
    loader,
    teacher_cache,
    device,
    damage_criterion,
    temperature,
    kd_weight,
    reliability,
):
    model.eval()

    total_damage_loss = 0.0
    total_samples = 0

    all_labels = []
    all_predictions = []
    all_student_logits = []
    all_teacher_logits = []

    with torch.inference_mode():
        for batch in loader:
            sar_pre = batch["sar_pre"].to(device)
            sar_post = batch["sar_post"].to(device)
            labels = batch["label"].to(device)

            teacher_logits = torch.stack(
                [teacher_cache[sid] for sid in batch["sample_id"]]
            ).to(device)

            student_logits = model(sar_pre, sar_post)

            if student_logits.shape != teacher_logits.shape:
                raise RuntimeError("Student/teacher logit shape mismatch.")

            damage_loss = damage_criterion(student_logits, labels)

            if not torch.isfinite(damage_loss):
                raise RuntimeError("Non-finite validation damage loss.")

            batch_size = labels.size(0)
            total_damage_loss += damage_loss.item() * batch_size
            total_samples += batch_size

            all_labels.append(labels.cpu())
            all_predictions.extend(
                student_logits.argmax(1).cpu().tolist()
            )
            all_student_logits.append(student_logits.float().cpu())
            all_teacher_logits.append(teacher_logits.float().cpu())

    labels_tensor = torch.cat(all_labels)
    student_tensor = torch.cat(all_student_logits)
    teacher_tensor = torch.cat(all_teacher_logits)

    kd_loss = validation_reliability_kd_loss(
        labels_tensor,
        teacher_tensor,
        student_tensor,
        temperature,
        reliability,
    )

    damage_loss_value = total_damage_loss / total_samples
    kd_loss_value = float(kd_loss.item())
    total_loss_value = damage_loss_value + kd_weight * kd_loss_value

    if not np.isfinite(total_loss_value):
        raise RuntimeError("Non-finite validation total loss.")

    metrics = calculate_metrics(
        labels_tensor.numpy(),
        np.asarray(all_predictions),
    )

    metrics["loss"] = float(total_loss_value)
    metrics["damage_loss"] = float(damage_loss_value)
    metrics["kd_loss"] = float(kd_loss_value)

    return metrics


def main():
    config_path = ROOT / "configs/m5_sar_kd_v5.json"
    config = json.loads(config_path.read_text())

    validate_config(config)

    if not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS is unavailable.")

    device = torch.device("mps")
    seed_everything(config["seed"])
    torch.set_num_threads(4)

    output_dir = ROOT / config["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    if any(output_dir.iterdir()):
        raise RuntimeError(
            f"M5 output directory is not empty: {output_dir}. "
            "Existing results will not be overwritten."
        )

    train_csv = ROOT / config["train_csv"]
    validation_csv = ROOT / config["validation_csv"]

    if not train_csv.is_file() or not validation_csv.is_file():
        raise FileNotFoundError("M5 train or validation CSV is missing.")

    print("=" * 70, flush=True)
    print("M5 V5 RELIABILITY-WEIGHTED SAR KNOWLEDGE DISTILLATION", flush=True)
    print("=" * 70, flush=True)
    print("Device: MPS | Precision: FP32", flush=True)
    print("Teacher pathway: full multimodal", flush=True)
    print("Teacher target: fused_logits", flush=True)
    print("Student input: shared-normalized SAR only", flush=True)
    print("Test split: NOT LOADED", flush=True)

    # --------------------------------------------------------
    # Load separate teacher and student datasets.
    # --------------------------------------------------------

    print("\nLoading student datasets...", flush=True)

    train_dataset = KD3SARSharedNormDataset(train_csv)
    validation_dataset = KD3SARSharedNormDataset(validation_csv)

    print("Loading validation teacher dataset...", flush=True)

    validation_teacher_dataset = KD3MultimodalDataset(validation_csv)

    if (
        len(train_dataset) == 0
        or len(validation_dataset) == 0
        or len(validation_teacher_dataset) == 0
    ):
        raise RuntimeError("M5 V5 datasets must be non-empty.")

    train_ids = validate_unique_sample_ids(
        train_dataset, "student training"
    )
    validation_ids = validate_unique_sample_ids(
        validation_dataset, "student validation"
    )

    validation_teacher_ids = validate_unique_sample_ids(
        validation_teacher_dataset, "teacher validation"
    )

    if validation_ids != validation_teacher_ids:
        raise RuntimeError("Validation student/teacher sample IDs differ.")

    if train_ids & validation_ids:
        raise RuntimeError("Training and validation sample IDs overlap.")

    # Reuse the previously verified M3 training logits.
    train_teacher_cache, reliability = load_training_teacher_cache(
        train_dataset,
        config["teacher"],
        device,
    )

    if set(train_teacher_cache) != train_ids:
        raise RuntimeError("Training teacher cache ID mismatch.")

    atomic_json_save(
        reliability,
        output_dir / "teacher_reliability_metadata.json",
    )

    print("Training teacher cache reused; no training M3 inference.", flush=True)

    print(f"Training samples: {len(train_dataset)}", flush=True)
    print(f"Validation samples: {len(validation_dataset)}", flush=True)

    # --------------------------------------------------------
    # Load and freeze the approved M3 teacher.
    # --------------------------------------------------------

    teacher_cfg = config["teacher"]
    teacher_path = ROOT / teacher_cfg["checkpoint"]

    if not teacher_path.is_file():
        raise FileNotFoundError(teacher_path)

    print("\nLoading M3 teacher checkpoint...", flush=True)

    checkpoint = torch.load(
        teacher_path,
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint.get("architecture") != teacher_cfg["architecture"]:
        raise RuntimeError("M3 teacher architecture mismatch.")

    if checkpoint.get("test_data_access") is not False:
        raise RuntimeError(
            "M3 checkpoint does not certify test_data_access=false."
        )

    if int(checkpoint.get("epoch", -1)) != teacher_cfg["checkpoint_epoch"]:
        raise RuntimeError("M3 teacher checkpoint epoch mismatch.")

    teacher = build_m3_teacher(
        optical_pretrained=False,
        checkpoint_swin_stage2=True,
        loss_mode="baseline",
    )

    teacher.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    teacher.to(device)
    teacher.eval()

    for parameter in teacher.parameters():
        parameter.requires_grad_(False)

    if any(parameter.requires_grad for parameter in teacher.parameters()):
        raise RuntimeError("M3 teacher is not fully frozen.")

    print("M3 teacher loaded and frozen.", flush=True)

    # --------------------------------------------------------
    # Generate independent train and validation caches.
    # --------------------------------------------------------

    print("\nGenerating full-multimodal validation teacher cache...", flush=True)

    validation_teacher_cache = cache_teacher_logits(
        validation_teacher_dataset,
        teacher,
        device,
        batch_size=teacher_cfg["cache_batch_size"],
        num_workers=teacher_cfg["cache_num_workers"],
    )

    if set(validation_teacher_cache) != validation_ids:
        raise RuntimeError("Validation teacher cache ID mismatch.")

    cache_metadata = {
        "teacher_architecture": teacher_cfg["architecture"],
        "teacher_checkpoint": teacher_cfg["checkpoint"],
        "teacher_epoch": teacher_cfg["checkpoint_epoch"],
        "teacher_pathway": "full_multimodal",
        "teacher_logits": "fused_logits",
        "training_cache_source": teacher_cfg["reuse_train_logits"],
        "train_samples": len(train_teacher_cache),
        "validation_samples": len(validation_teacher_cache),
        "test_data_access": False,
    }

    atomic_json_save(
        cache_metadata,
        output_dir / "teacher_cache_metadata.json",
    )

    del teacher, checkpoint
    del validation_teacher_dataset
    gc.collect()
    torch.mps.synchronize()

    print("Teacher released from device memory.", flush=True)

    # --------------------------------------------------------
    # Student DataLoaders.
    # --------------------------------------------------------

    generator = torch.Generator()
    generator.manual_seed(config["seed"])

    loader_options = {
        "batch_size": config["batch_size"],
        "num_workers": config["num_workers"],
        "pin_memory": False,
    }

    if config["num_workers"] > 0:
        loader_options["persistent_workers"] = config["persistent_workers"]
        loader_options["prefetch_factor"] = config["prefetch_factor"]

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=generator,
        **loader_options,
    )

    validation_loader = DataLoader(
        validation_dataset,
        shuffle=False,
        **loader_options,
    )

    print(f"Training batches/epoch: {len(train_loader)}", flush=True)
    print(f"Validation batches: {len(validation_loader)}", flush=True)

    # --------------------------------------------------------
    # Fresh M2 SAR student.
    # --------------------------------------------------------

    model = M2SARSiameseVMamba(
        num_classes=config["model"]["num_classes"]
    ).to(device)

    actual_parameters = sum(
        parameter.numel() for parameter in model.parameters()
    )

    expected_parameters = 31118612

    if actual_parameters != expected_parameters:
        raise RuntimeError(
            f"M2 parameter mismatch: expected {expected_parameters}, "
            f"found {actual_parameters}."
        )

    if model.feature_dim != config["model"]["feature_dim"]:
        raise RuntimeError("M2 feature dimension mismatch.")

    if model.fusion_dim != config["model"]["fusion_dim"]:
        raise RuntimeError("M2 fusion dimension mismatch.")

    criterion = WeightedCrossEntropyLoss(
        config["loss"]["class_weights"]
    ).to(device)

    optimizer = make_optimizer(
        model,
        config["optimizer"],
    )

    scheduler_config = config["scheduler"]

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode=scheduler_config["mode"],
        factor=scheduler_config["factor"],
        patience=scheduler_config["patience"],
        threshold=scheduler_config["threshold"],
        threshold_mode=scheduler_config["threshold_mode"],
        min_lr=scheduler_config["min_lr"],
    )

    temperature = config["loss"]["temperature"]
    kd_weight = config["loss"]["kd_weight"]

    best_score = float("-inf")
    best_epoch = None
    epochs_without_improvement = 0
    history = []

    latest_path = output_dir / "latest.pt"
    best_path = output_dir / "best.pt"

    print("\nM5 STUDENT TRAINING", flush=True)
    print(f"Parameters: {actual_parameters:,}", flush=True)
    print(f"Maximum epochs: {config['max_epochs']}", flush=True)
    print(f"Batch size: {config['batch_size']}", flush=True)
    print(f"Weighted CE class weights: {config['loss']['class_weights']}", flush=True)
    print(f"KD temperature: {temperature}", flush=True)
    print(f"KD coefficient: {kd_weight}", flush=True)
    print("Student initialization: fresh; no M2 checkpoint loaded", flush=True)

    # --------------------------------------------------------
    # Training.
    # --------------------------------------------------------

    for epoch in range(1, config["max_epochs"] + 1):
        model.train()
        epoch_start = time.perf_counter()

        running_loss = 0.0
        running_damage = 0.0
        running_kd = 0.0
        samples_seen = 0

        print(
            f"\n{'=' * 65}\nM5 SAR KD | Epoch {epoch}/{config['max_epochs']}\n{'=' * 65}",
            flush=True,
        )

        for step, batch in enumerate(train_loader, start=1):
            sar_pre = batch["sar_pre"].to(device)
            sar_post = batch["sar_post"].to(device)
            labels = batch["label"].to(device)

            teacher_logits = torch.stack(
                [train_teacher_cache[sid] for sid in batch["sample_id"]]
            ).to(device)

            optimizer.zero_grad(set_to_none=True)

            student_logits = model(sar_pre, sar_post)

            if student_logits.shape != teacher_logits.shape:
                raise RuntimeError("Student/teacher logit shape mismatch.")

            damage_loss = criterion(student_logits, labels)

            kd_loss = reliability_weighted_kd_loss(
                student_logits,
                teacher_logits,
                labels,
                temperature,
                reliability,
            )

            loss = damage_loss + kd_weight * kd_loss

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite training loss at epoch {epoch}, step {step}."
                )

            loss.backward()
            optimizer.step()

            batch_size = labels.size(0)

            running_loss += loss.item() * batch_size
            running_damage += damage_loss.item() * batch_size
            running_kd += kd_loss.item() * batch_size
            samples_seen += batch_size

            if step == 1 or step % 100 == 0 or step == len(train_loader):
                print(
                    f"  Step {step}/{len(train_loader)} "
                    f"| total={loss.item():.5f} "
                    f"| damage={damage_loss.item():.5f} "
                    f"| KD={kd_loss.item():.5f}",
                    flush=True,
                )

        torch.mps.synchronize()

        training_seconds = time.perf_counter() - epoch_start

        train_loss = running_loss / samples_seen
        train_damage_loss = running_damage / samples_seen
        train_kd_loss = running_kd / samples_seen

        print("\nRunning complete validation...", flush=True)

        validation_metrics = evaluate(
            model,
            validation_loader,
            validation_teacher_cache,
            device,
            criterion,
            temperature,
            kd_weight,
            reliability,
        )

        score = validation_metrics["damaged_class_macro_f1"]

        if not np.isfinite(score):
            raise RuntimeError("Validation checkpoint metric is non-finite.")

        scheduler.step(score)

        improved = score > best_score

        if improved:
            best_score = score
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        current_lr = [
            float(group["lr"])
            for group in optimizer.param_groups
        ]

        record = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "train_damage_loss": float(train_damage_loss),
            "train_kd_loss": float(train_kd_loss),
            "validation": validation_metrics,
            "checkpoint_metric": "damaged_class_macro_f1",
            "checkpoint_score": float(score),
            "best_score": float(best_score),
            "best_epoch": best_epoch,
            "learning_rates": current_lr,
            "training_seconds": float(training_seconds),
        }

        history.append(record)

        atomic_json_save(
            history,
            output_dir / "training_history.json",
        )

        atomic_json_save(
            record,
            output_dir / f"epoch_{epoch:03d}_metrics.json",
        )

        checkpoint_payload = {
            "architecture": "M5_SARSiameseVMamba_ReliabilityWeightedKD",
            "student_architecture": "M2SARSiameseVMamba",
            "experiment_id": config["experiment"],
            "teacher_architecture": teacher_cfg["architecture"],
            "teacher_checkpoint": teacher_cfg["checkpoint"],
            "teacher_epoch": teacher_cfg["checkpoint_epoch"],
            "teacher_pathway": "full_multimodal",
            "teacher_logits": "fused_logits",
            "epoch": epoch,
            "best_epoch": best_epoch,
            "model_state_dict": {
                key: value.detach().cpu()
                for key, value in model.state_dict().items()
            },
            "optimizer_state_dict": optimizer_state_to_cpu(
                optimizer.state_dict()
            ),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_score": best_score,
            "epochs_without_improvement": epochs_without_improvement,
            "history": history,
            "reliability": reliability,
            "config": config,
            "test_data_access": False,
        }

        atomic_save(checkpoint_payload, latest_path)

        if improved:
            atomic_save(checkpoint_payload, best_path)
            print("Saved new best M5 checkpoint.", flush=True)

        del checkpoint_payload
        gc.collect()

        print(
            f"\nEpoch {epoch} summary | "
            f"train_loss={train_loss:.5f} | "
            f"val_loss={validation_metrics['loss']:.5f} | "
            f"val_accuracy={validation_metrics['accuracy']:.5f} | "
            f"val_damaged_macro_f1={score:.5f} | "
            f"best={best_score:.5f} | "
            f"best_epoch={best_epoch} | "
            f"LR={current_lr[0]:.2e} | "
            f"time={training_seconds:.1f}s",
            flush=True,
        )

        print(
            "Validation per-class recall "
            "[no-damage, minor, major, destroyed]: "
            f"{validation_metrics['per_class_recall']}",
            flush=True,
        )

        print(
            f"Checkpoints updated: latest.pt"
            f"{' and best.pt' if improved else ''}",
            flush=True,
        )

        if (
            config["early_stopping"]["enabled"]
            and epochs_without_improvement
            >= config["early_stopping"]["patience"]
        ):
            print(
                f"Early stopping. Best validation damaged macro-F1: "
                f"{best_score:.6f} at epoch {best_epoch}.",
                flush=True,
            )
            break

    atomic_json_save(
        {
            "experiment": config["experiment"],
            "best_epoch": best_epoch,
            "best_damaged_class_macro_f1": best_score,
            "best_validation_metrics": (
                history[best_epoch - 1]["validation"]
                if best_epoch > 0 else None
            ),
            "epochs_completed": len(history),
            "reliability": reliability,
            "loss_design": config["loss"],
            "teacher_checkpoint": teacher_cfg["checkpoint"],
            "teacher_epoch": teacher_cfg["checkpoint_epoch"],
            "test_data_access": False,
        },
        output_dir / "final_summary.json",
    )

    del train_teacher_cache, validation_teacher_cache
    del train_loader, validation_loader
    gc.collect()
    torch.mps.synchronize()

    print("\nM5 training completed.", flush=True)
    print(f"Best epoch: {best_epoch}", flush=True)
    print(f"Best damaged-class macro-F1: {best_score:.6f}", flush=True)
    print(f"Results: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
