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
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from torch.utils.data import DataLoader

from models.m1_optical import M1OpticalSiameseSwin
from models.m3_multimodal_teacher import build_m3_teacher
from scripts.kd3_optical_dataset import KD3OpticalDataset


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


def make_optimizer(model, config):
    decay, no_decay = [], []

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue

        if (
            parameter.ndim <= 1
            or name.endswith(".bias")
            or any(k in name.lower() for k in ("norm", "ln", "bn"))
        ):
            no_decay.append(parameter)
        else:
            decay.append(parameter)

    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": config["weight_decay"]},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=config["learning_rate"],
    )


def cache_teacher_logits(dataset, teacher, device, batch_size, num_workers):
    """Cache optical-only M3 logits, keyed by sample_id."""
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
            pre = batch["optical_pre"].to(device)
            post = batch["optical_post"].to(device)
            size = pre.shape[0]

            optical_mask = torch.ones(size, dtype=torch.bool, device=device)
            sar_mask = torch.zeros(size, dtype=torch.bool, device=device)

            output = teacher(
                pre_optical=pre,
                post_optical=post,
                pre_sar=None,
                post_sar=None,
                optical_mask=optical_mask,
                sar_mask=sar_mask,
            )

            logits = output["optical_logits"].detach().float().cpu()

            for sample_id, logit in zip(batch["sample_id"], logits):
                if sample_id in cache:
                    raise RuntimeError(f"Duplicate sample_id in teacher cache: {sample_id}")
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
        "accuracy": float(accuracy_score(labels, predictions)),
        "four_class_macro_f1": float(
            f1_score(labels, predictions, labels=[0, 1, 2, 3],
                     average="macro", zero_division=0)
        ),
        "damaged_class_macro_f1": float(
            f1_score(labels, predictions, labels=[1, 2, 3],
                     average="macro", zero_division=0)
        ),
        "per_class_recall": recall_score(
            labels, predictions, labels=[0, 1, 2, 3],
            average=None, zero_division=0,
        ).tolist(),
        "confusion_matrix": confusion_matrix(
            labels, predictions, labels=[0, 1, 2, 3]
        ).tolist(),
    }


def evaluate(model, loader, teacher_cache, device, damage_criterion,
             change_criterion, change_weight, temperature, kd_weight):
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_labels, all_predictions = [], []

    with torch.no_grad():
        for batch in loader:
            pre = batch["optical_pre"].to(device)
            post = batch["optical_post"].to(device)
            labels = batch["label"].to(device)
            change_labels = batch["change_label"].to(device)

            teacher_logits = torch.stack(
                [teacher_cache[sid] for sid in batch["sample_id"]]
            ).to(device)

            damage_logits, change_logits = model(pre, post)

            damage_loss = damage_criterion(damage_logits, labels)
            change_loss = change_criterion(
                change_logits.view(-1), change_labels
            )
            kd_loss = F.kl_div(
                F.log_softmax(damage_logits / temperature, dim=1),
                F.softmax(teacher_logits / temperature, dim=1),
                reduction="batchmean",
            ) * (temperature ** 2)

            loss = (
                damage_loss
                + change_weight * change_loss
                + kd_weight * kd_loss
            )

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size
            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(damage_logits.argmax(1).cpu().tolist())

    metrics = calculate_metrics(
        np.asarray(all_labels), np.asarray(all_predictions)
    )
    metrics["loss"] = total_loss / total_samples
    return metrics


def main():
    config_path = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "configs/m4_optical_kd.json")
    config = json.loads(config_path.read_text())

    if config.get("test_data_access") is not False:
        raise RuntimeError("M4 must not access the test split.")

    if not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS is unavailable.")

    device = torch.device("mps")
    seed_everything(config["seed"])

    output_dir = ROOT / config["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    if any(output_dir.iterdir()):
        raise RuntimeError(
            f"M4 output directory is not empty: {output_dir}. "
            "Choose a new output directory; existing results are preserved."
        )

    train_dataset = KD3OpticalDataset(ROOT / config["train_csv"])
    validation_dataset = KD3OpticalDataset(ROOT / config["validation_csv"])

    print("=" * 68, flush=True)
    print("M4 OPTICAL KNOWLEDGE DISTILLATION", flush=True)
    print("=" * 68, flush=True)
    print(f"Training samples: {len(train_dataset)}", flush=True)
    print(f"Validation samples: {len(validation_dataset)}", flush=True)
    print("Test split: NOT LOADED", flush=True)

    teacher_cfg = config["teacher"]
    teacher_path = ROOT / teacher_cfg["checkpoint"]
    if not teacher_path.is_file():
        raise FileNotFoundError(teacher_path)

    checkpoint = torch.load(
        teacher_path, map_location="cpu", weights_only=True
    )

    if checkpoint.get("architecture") != teacher_cfg["architecture"]:
        raise RuntimeError("M3 teacher architecture mismatch.")
    if checkpoint.get("test_data_access") is not False:
        raise RuntimeError("M3 checkpoint does not certify test_data_access=false.")
    if int(checkpoint.get("epoch", -1)) != teacher_cfg["checkpoint_epoch"]:
        raise RuntimeError("M3 teacher checkpoint epoch mismatch.")

    teacher = build_m3_teacher(
        optical_pretrained=False,
        checkpoint_swin_stage2=True,
        loss_mode="baseline",
    )
    teacher.load_state_dict(checkpoint["model_state_dict"], strict=True)
    teacher.to(device)
    teacher.eval()

    for parameter in teacher.parameters():
        parameter.requires_grad_(False)

    print("M3 teacher loaded and frozen.", flush=True)
    print("Generating optical-only training teacher logits...", flush=True)
    train_teacher_cache = cache_teacher_logits(
        train_dataset, teacher, device,
        batch_size=4, num_workers=0,
    )

    print("Generating optical-only validation teacher logits...", flush=True)
    validation_teacher_cache = cache_teacher_logits(
        validation_dataset, teacher, device,
        batch_size=4, num_workers=0,
    )

    del teacher, checkpoint
    gc.collect()
    torch.mps.synchronize()

    print("Teacher released from device memory.", flush=True)

    train_generator = torch.Generator()
    train_generator.manual_seed(config["seed"])

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=config["num_workers"],
        drop_last=False,
        pin_memory=False,
        generator=train_generator,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=config["num_workers"],
        drop_last=False,
        pin_memory=False,
    )

    model = M1OpticalSiameseSwin(
        num_classes=config["model"]["num_classes"],
        img_size=config["model"]["img_size"],
    ).to(device)

    optimizer = make_optimizer(model, config["optimizer"])

    loss_cfg = config["loss"]
    class_weights = loss_cfg.get("class_weights")
    weight_tensor = (
        torch.tensor(class_weights, dtype=torch.float32, device=device)
        if class_weights is not None else None
    )
    if weight_tensor is not None:
        if len(class_weights) != config["model"]["num_classes"]:
            raise ValueError("class_weights length must match num_classes.")
        if any(w <= 0 for w in class_weights):
            raise ValueError("All class_weights must be positive.")

    damage_criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    change_criterion = nn.BCEWithLogitsLoss()

    temperature = float(loss_cfg["temperature"])
    kd_weight = float(loss_cfg["kd_weight"])
    change_weight = float(loss_cfg["change_weight"])

    scheduler_cfg = config["scheduler"]
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode=scheduler_cfg["mode"],
        factor=scheduler_cfg["factor"],
        patience=scheduler_cfg["patience"],
        threshold=scheduler_cfg["threshold"],
        threshold_mode=scheduler_cfg["threshold_mode"],
        min_lr=scheduler_cfg["min_lr"],
    )

    best_score = float("-inf")
    epochs_without_improvement = 0
    history = []

    print(f"Student parameters: {sum(p.numel() for p in model.parameters()):,}",
          flush=True)
    print(f"Temperature: {temperature}", flush=True)
    print(f"KD coefficient: {kd_weight}", flush=True)

    for epoch in range(1, config["max_epochs"] + 1):
        model.train()
        epoch_start = time.perf_counter()
        running_loss = 0.0
        running_damage = 0.0
        running_change = 0.0
        running_kd = 0.0
        samples_seen = 0

        print(
            f"\nM4 TRAINING | Epoch {epoch}/{config['max_epochs']}",
            flush=True,
        )

        for step, batch in enumerate(train_loader, start=1):
            pre = batch["optical_pre"].to(device)
            post = batch["optical_post"].to(device)
            labels = batch["label"].to(device)
            change_labels = batch["change_label"].to(device)

            teacher_logits = torch.stack(
                [train_teacher_cache[sid] for sid in batch["sample_id"]]
            ).to(device)

            optimizer.zero_grad(set_to_none=True)

            damage_logits, change_logits = model(pre, post)

            damage_loss = damage_criterion(damage_logits, labels)
            change_loss = change_criterion(
                change_logits.view(-1), change_labels
            )
            kd_loss = F.kl_div(
                F.log_softmax(damage_logits / temperature, dim=1),
                F.softmax(teacher_logits / temperature, dim=1),
                reduction="batchmean",
            ) * (temperature ** 2)

            loss = (
                damage_loss
                + change_weight * change_loss
                + kd_weight * kd_loss
            )

            loss.backward()
            optimizer.step()

            batch_size = labels.size(0)
            samples_seen += batch_size
            running_loss += loss.item() * batch_size
            running_damage += damage_loss.item() * batch_size
            running_change += change_loss.item() * batch_size
            running_kd += kd_loss.item() * batch_size

            if step % 100 == 0 or step == len(train_loader):
                print(
                    f"  Step {step}/{len(train_loader)} "
                    f"loss={loss.item():.5f} "
                    f"damage={damage_loss.item():.5f} "
                    f"change={change_loss.item():.5f} "
                    f"kd={kd_loss.item():.5f}",
                    flush=True,
                )

        torch.mps.synchronize()
        training_seconds = time.perf_counter() - epoch_start

        print("Running validation...", flush=True)
        validation_metrics = evaluate(
            model,
            validation_loader,
            validation_teacher_cache,
            device,
            damage_criterion,
            change_criterion,
            change_weight,
            temperature,
            kd_weight,
        )

        score = validation_metrics["damaged_class_macro_f1"]
        scheduler.step(score)

        improved = score > best_score + config["early_stopping"]["min_delta"]
        if improved:
            best_score = score
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        record = {
            "epoch": epoch,
            "mean_training_loss": running_loss / samples_seen,
            "mean_damage_loss": running_damage / samples_seen,
            "mean_change_loss": running_change / samples_seen,
            "mean_kd_loss": running_kd / samples_seen,
            "training_seconds": training_seconds,
            "validation": validation_metrics,
            "checkpoint_score": score,
            "improved": improved,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(record)
        print(json.dumps(record, indent=2), flush=True)

        checkpoint = {
            "architecture": "M4_OpticalSiameseSwin_KD",
            "student_architecture": "M1OpticalSiameseSwin",
            "teacher_architecture": teacher_cfg["architecture"],
            "teacher_checkpoint": teacher_cfg["checkpoint"],
            "teacher_epoch": teacher_cfg["checkpoint_epoch"],
            "teacher_pathway": "optical_only",
            "epoch": epoch,
            "model_state_dict": {
                k: v.detach().cpu() for k, v in model.state_dict().items()
            },
            "optimizer_state_dict": optimizer_state_to_cpu(optimizer.state_dict()),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_score": best_score,
            "epochs_without_improvement": epochs_without_improvement,
            "history": history,
            "config": config,
            "test_data_access": False,
        }

        atomic_save(checkpoint, output_dir / "latest.pt")
        if improved:
            atomic_save(checkpoint, output_dir / "best.pt")
            print("Saved new best M4 checkpoint.", flush=True)

        metrics_path = output_dir / f"epoch_{epoch:03d}_metrics.json"
        temporary = metrics_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(record, indent=2))
        temporary.replace(metrics_path)

        del checkpoint
        gc.collect()

        if (
            config["early_stopping"]["enabled"]
            and epochs_without_improvement
            >= config["early_stopping"]["patience"]
        ):
            print(
                f"Early stopping. Best validation damaged macro-F1: {best_score:.6f}",
                flush=True,
            )
            break

    (output_dir / "training_history.json").write_text(
        json.dumps(history, indent=2)
    )

    print("\nM4 training completed.", flush=True)
    print(f"Best validation damaged macro-F1: {best_score:.6f}", flush=True)
    print(f"Output: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
