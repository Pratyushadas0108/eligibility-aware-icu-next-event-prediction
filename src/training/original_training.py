# Transformer and XAI extension
# Recovered from executed Notebook 16 Cell 17.
#
# Runtime dependencies supplied by the audited setup:
# DATASETS, POOLED_DATA, DEVICE, TRAIN_COUNTS,
# correction_collate, sha256_file.
#
# This module does not load patient data or start training.

import gc
import json
import time
import random
import hashlib

from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import (
    Dataset,
    DataLoader,
    Sampler,
)

from sklearn.metrics import (
    average_precision_score,
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

def set_experiment_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    torch.cuda.manual_seed_all(seed)

class MatchedFusionDataset(Dataset):

    def __init__(
        self,
        sequence_dataset,
        pooled_data,
    ):

        self.sequence_dataset = sequence_dataset

        self.entries = sequence_dataset.entries

        sequence_ids = np.asarray([
            entry[2]

            for entry in self.entries
        ], dtype=np.int64)

        pooled_ids = np.asarray(
            pooled_data["stay_ids"],
            dtype=np.int64,
        )

        assert len(np.unique(sequence_ids)) == len(sequence_ids)

        assert len(np.unique(pooled_ids)) == len(pooled_ids)

        assert set(sequence_ids) == set(pooled_ids)

        alignment = pd.Index(
            pooled_ids
        ).get_indexer(sequence_ids)

        assert (alignment >= 0).all()

        sequence_labels = np.asarray([
            sequence_dataset.labels_by_id[int(i)]

            for i in sequence_ids
        ])

        assert np.array_equal(
            sequence_labels,
            pooled_data["labels"][alignment],
        )

        self.X = np.asarray(
            pooled_data["X"][alignment],
            dtype=np.float32,
        )

        assert self.X.shape == (
            len(sequence_dataset), 414
        )

        assert np.isfinite(self.X).all()

    def __len__(self):

        return len(self.sequence_dataset)

    def __getitem__(self, index):

        item = self.sequence_dataset[index]

        item["pooled"] = torch.from_numpy(
            self.X[index].copy()
        )

        return item

def matched_fusion_collate(items):

    batch = correction_collate(items)

    batch["pooled"] = torch.stack([
        item["pooled"]

        for item in items
    ])

    return batch

class ShardBatchSampler(Sampler):

    def __init__(
        self,
        dataset,
        batch_size=32,
        seed=2026,
    ):

        self.batch_size = int(batch_size)

        self.seed = int(seed)

        self.epoch = 0

        groups = defaultdict(list)

        for index, entry in enumerate(
            dataset.entries
        ):

            shard_number = int(entry[0])

            groups[shard_number].append(index)

        self.groups = dict(groups)

        self.n = len(dataset)

        assert sum(
            len(v) for v in self.groups.values()
        ) == self.n

    def set_epoch(self, epoch):

        self.epoch = int(epoch)

    def __iter__(self):

        rng = np.random.default_rng(
            self.seed * 1000 + self.epoch
        )

        keys = np.asarray(
            sorted(self.groups)
        )

        rng.shuffle(keys)

        ordered_indices = []

        for shard in keys:

            indices = np.asarray(
                self.groups[int(shard)]
            ).copy()

            rng.shuffle(indices)

            ordered_indices.extend(
                indices.tolist()
            )

        assert len(ordered_indices) == self.n

        for start in range(
            0, self.n, self.batch_size
        ):

            yield ordered_indices[
                start:start + self.batch_size
            ]

    def __len__(self):

        return (
            self.n + self.batch_size - 1
        ) // self.batch_size

def create_development_loaders(
    seed,
    batch_size=32,
    use_pooled=False,
):

    if use_pooled:

        train_dataset = MatchedFusionDataset(
            DATASETS["train"],
            POOLED_DATA["train"],
        )

        val_dataset = MatchedFusionDataset(
            DATASETS["validation"],
            POOLED_DATA["validation"],
        )

        collate_fn = matched_fusion_collate

    else:

        train_dataset = DATASETS["train"]

        val_dataset = DATASETS["validation"]

        collate_fn = correction_collate

    train_sampler = ShardBatchSampler(
        train_dataset,
        batch_size=batch_size,
        seed=seed,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        collate_fn=collate_fn,
        pin_memory=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=collate_fn,
        pin_memory=True,
        num_workers=0,
    )

    return (
        train_loader,
        val_loader,
        train_sampler,
    )

def development_metrics(
    labels,
    probabilities,
):

    labels = np.asarray(
        labels,
        dtype=np.int64,
    )

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    assert labels.ndim == 1

    assert set(np.unique(labels)) == {
        0, 1, 2, 3
    }

    assert probabilities.shape == (
        len(labels), 4
    )

    assert np.isfinite(probabilities).all()

    assert (probabilities >= 0).all()

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-6,
    )

    one_hot = np.eye(4)[labels]

    predicted = probabilities.argmax(axis=1)

    ap = average_precision_score(
        one_hot,
        probabilities,
        average=None,
    )

    return {

        "macro_ap": float(ap.mean()),

        "accuracy": float(
            accuracy_score(labels, predicted)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                labels, predicted
            )
        ),

        "macro_f1": float(
            f1_score(
                labels,
                predicted,
                labels=[0, 1, 2, 3],
                average="macro",
                zero_division=0,
            )
        ),

        "multiclass_brier_sum": float(
            np.square(
                probabilities - one_hot
            ).sum(axis=1).mean()
        ),

        "class_AP": ap.tolist(),

        "class_precision": precision_score(
            labels,
            predicted,
            labels=[0, 1, 2, 3],
            average=None,
            zero_division=0,
        ).tolist(),

        "class_recall": recall_score(
            labels,
            predicted,
            labels=[0, 1, 2, 3],
            average=None,
            zero_division=0,
        ).tolist(),
    }

def make_loss(
    loss_name="unweighted_ce",
):

    if loss_name == "unweighted_ce":

        return nn.CrossEntropyLoss()

    elif loss_name == "sqrt_inverse_frequency_ce":

        weights = np.sqrt(
            TRAIN_COUNTS.sum()
            / TRAIN_COUNTS
        )

    elif loss_name == "inverse_frequency_ce":

        weights = (
            TRAIN_COUNTS.sum()
            / TRAIN_COUNTS
        )

    else:

        raise ValueError(
            f"Unknown loss: {loss_name}"
        )

    # Normalize average class weight to one.
    weights = weights / weights.mean()

    weights = torch.tensor(
        weights,
        dtype=torch.float32,
        device=DEVICE,
    )

    return nn.CrossEntropyLoss(
        weight=weights
    )

def batch_forward(
    model,
    batch,
    use_pooled=False,
):

    inputs = {
        key: value.to(
            DEVICE,
            non_blocking=True,
        )

        for key, value in batch["inputs"].items()
    }

    # Same clipping applied to all event models.

    inputs["numeric_values"] = (
        inputs["numeric_values"]
        .clamp(-10, 10)
    )

    if use_pooled:

        pooled = batch["pooled"].to(
            DEVICE,
            non_blocking=True,
        )

        logits = model(inputs, pooled)

    else:

        logits = model(inputs)

    assert logits.shape == (
        len(batch["labels"]), 4
    )

    return logits

def evaluate_development_model(
    model,
    loader,
    use_pooled=False,
):

    model.eval()

    ids = []
    labels = []
    probabilities = []

    with torch.inference_mode():

        for batch in loader:

            logits = batch_forward(
                model,
                batch,
                use_pooled=use_pooled,
            )

            assert torch.isfinite(logits).all()

            p = torch.softmax(
                logits.float(),
                dim=-1,
            )

            probabilities.append(
                p.cpu().numpy()
            )

            ids.append(
                batch["audit_stay_ids"].numpy()
            )

            labels.append(
                batch["labels"].numpy()
            )

    ids = np.concatenate(ids)

    labels = np.concatenate(labels)

    probabilities = np.concatenate(
        probabilities
    ).astype(np.float64)

    assert len(ids) == 2621

    assert len(np.unique(ids)) == 2621

    reference_ids = POOLED_DATA[
        "validation"
    ]["stay_ids"]

    reference_y = POOLED_DATA[
        "validation"
    ]["labels"]

    assert set(ids) == set(reference_ids)

    index = pd.Index(ids).get_indexer(
        reference_ids
    )

    assert (index >= 0).all()

    ids = ids[index]

    labels = labels[index]

    probabilities = probabilities[index]

    assert np.array_equal(
        labels,
        reference_y,
    )

    return {
        "stay_ids": ids,
        "labels": labels,
        "probabilities": probabilities,
        "metrics": development_metrics(
            labels,
            probabilities,
        ),
    }

def save_checkpoint_atomic(
    obj,
    destination,
):

    destination = Path(destination)

    temporary = destination.with_suffix(
        destination.suffix + ".tmp"
    )

    torch.save(
        obj,
        temporary,
    )

    temporary.replace(destination)

def save_json_atomic(
    obj,
    destination,
):

    destination = Path(destination)

    temporary = destination.with_suffix(
        destination.suffix + ".tmp"
    )

    temporary.write_text(
        json.dumps(obj, indent=2),
        encoding="utf-8",
    )

    temporary.replace(destination)

def train_development_model(
    model_factory,
    experiment_id,
    seed,
    output_root,
    model_description,
    use_pooled=False,
    loss_name="unweighted_ce",
    learning_rate=3e-4,
    weight_decay=1e-4,
    batch_size=32,
    max_epochs=30,
    patience=6,
    gradient_clip=1.0,
    mixed_precision=False,
):

    assert experiment_id not in {
        "B00", "historical_v3"
    }

    assert seed in [2026, 2027, 2028]

    set_experiment_seed(seed)

    run_root = (
        Path(output_root)
        / experiment_id
        / f"seed_{seed}"
    )

    # Prevent accidental overwriting of previous runs.

    if run_root.exists():

        raise FileExistsError(
            f"Run directory already exists: {run_root}. "
            "Inspect existing state before retrying."
        )

    run_root.mkdir(
        parents=True,
        exist_ok=False,
    )

    checkpoint_path = (
        run_root / "selected_model.pt"
    )

    latest_checkpoint_path = (
        run_root / "latest_training_state.pt"
    )

    run_config = {
        "experiment_id": experiment_id,
        "seed": seed,
        "model_description": model_description,
        "use_pooled": use_pooled,
        "loss_name": loss_name,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "batch_size": batch_size,
        "max_epochs": max_epochs,
        "patience": patience,
        "gradient_clip": gradient_clip,
        "mixed_precision": mixed_precision,
        "train_n": 12785,
        "validation_n": 2621,
        "output_mode": "unrestricted_four_class",
        "model_selection": "validation_macro_ap",
        "test_used": False,
    }

    save_json_atomic(
        run_config,
        run_root / "run_config.json",
    )

    save_json_atomic(
        {"status": "TRAINING"},
        run_root / "run_state.json",
    )

    model = model_factory().to(DEVICE)

    parameter_count = sum(
        p.numel()

        for p in model.parameters()

        if p.requires_grad
    )

    criterion = make_loss(loss_name)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=mixed_precision,
    )

    train_loader, val_loader, sampler = (
        create_development_loaders(
            seed=seed,
            batch_size=batch_size,
            use_pooled=use_pooled,
        )
    )

    best_score = -np.inf

    best_epoch = None

    epochs_without_improvement = 0

    history = []

    print("\n" + "=" * 75)
    print(experiment_id, "| Seed:", seed)
    print("Trainable parameters:", parameter_count)
    print("Loss:", loss_name)
    print("Mixed precision:", mixed_precision)
    print("=" * 75)

    for epoch in range(
        1, max_epochs + 1
    ):

        epoch_start = time.monotonic()

        set_experiment_seed(
            seed * 1000 + epoch
        )

        sampler.set_epoch(epoch)

        model.train()

        total_loss = 0.0

        total_examples = 0

        for batch in train_loader:

            labels = batch["labels"].to(
                DEVICE,
                non_blocking=True,
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=mixed_precision,
            ):

                logits = batch_forward(
                    model,
                    batch,
                    use_pooled=use_pooled,
                )

                loss = criterion(
                    logits,
                    labels,
                )

            if not torch.isfinite(loss):

                raise RuntimeError(
                    "Non-finite training loss."
                )

            scaler.scale(loss).backward()

            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                gradient_clip,
            )

            scaler.step(optimizer)

            scaler.update()

            total_loss += (
                loss.detach().item()
                * len(labels)
            )

            total_examples += len(labels)

        assert total_examples == 12785

        result = evaluate_development_model(
            model,
            val_loader,
            use_pooled=use_pooled,
        )

        metrics = result["metrics"]

        score = metrics["macro_ap"]

        improved = score > best_score

        record = {
            "epoch": epoch,
            "train_loss": (
                total_loss / total_examples
            ),
            "validation_macro_ap": score,
            "validation_accuracy":
                metrics["accuracy"],
            "validation_balanced_accuracy":
                metrics["balanced_accuracy"],
            "validation_macro_f1":
                metrics["macro_f1"],
            "validation_brier":
                metrics["multiclass_brier_sum"],
            "class_0_AP": metrics["class_AP"][0],
            "class_1_AP": metrics["class_AP"][1],
            "class_2_AP": metrics["class_AP"][2],
            "class_3_AP": metrics["class_AP"][3],
            "elapsed_seconds": (
                time.monotonic() - epoch_start
            ),
            "selected": improved,
        }

        history.append(record)

        pd.DataFrame(history).to_csv(
            run_root / "training_history.csv",
            index=False,
        )

        print(
            f"Epoch {epoch:02d} | "
            f"loss={record['train_loss']:.5f} | "
            f"AP={score:.6f} | "
            f"vent_AP={metrics['class_AP'][2]:.6f} | "
            f"vaso_AP={metrics['class_AP'][3]:.6f} | "
            f"{'BEST' if improved else ''}"
        )

        if improved:

            best_score = score

            best_epoch = epoch

            epochs_without_improvement = 0

            save_checkpoint_atomic(
                {
                    "model_state_dict": {
                        k: v.detach().cpu()

                        for k, v in model.state_dict().items()
                    },
                    "seed": seed,
                    "best_epoch": best_epoch,
                    "validation_macro_ap": best_score,
                    "run_config": run_config,
                    "trainable_parameters": parameter_count,
                },
                checkpoint_path,
            )

            np.savez_compressed(
                run_root
                / "RESTRICTED_selected_validation_predictions.npz",

                stay_ids=result["stay_ids"],

                labels=result["labels"],

                probabilities=result["probabilities"],
            )

            save_json_atomic(
                metrics,
                run_root / "selected_metrics.json",
            )

        else:

            epochs_without_improvement += 1

        # Preserve latest training state separately.

        save_checkpoint_atomic(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "epoch": epoch,
                "seed": seed,
                "best_epoch": best_epoch,
                "best_macro_ap": float(best_score),
                "epochs_without_improvement":
                    epochs_without_improvement,
            },
            latest_checkpoint_path,
        )

        if epochs_without_improvement >= patience:

            print(
                "Early stopping at epoch",
                epoch,
            )

            break

    assert checkpoint_path.exists()

    # Verify the selected checkpoint can be reloaded.

    selected = torch.load(
        checkpoint_path,
        weights_only=True,
        map_location="cpu",
    )

    model.load_state_dict(
        selected["model_state_dict"],
        strict=True,
    )

    selected_result = evaluate_development_model(
        model,
        val_loader,
        use_pooled=use_pooled,
    )

    with np.load(
        run_root
        / "RESTRICTED_selected_validation_predictions.npz",
        allow_pickle=False,
    ) as z:

        assert np.array_equal(
            selected_result["stay_ids"],
            z["stay_ids"],
        )

        probability_replay_error = float(
            np.max(
                np.abs(
                    selected_result["probabilities"]
                    - z["probabilities"]
                )
            )
        )

    assert probability_replay_error <= 1e-4

    summary = {
        "status": "COMPLETE",
        "experiment_id": experiment_id,
        "seed": seed,
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "best_macro_ap": float(best_score),
        "trainable_parameters": parameter_count,
        "metrics": selected_result["metrics"],
        "checkpoint_replay_error":
            probability_replay_error,
        "checkpoint_sha256":
            sha256_file(checkpoint_path),
        "test_used": False,
    }

    save_json_atomic(
        summary,
        run_root / "summary.json",
    )

    save_json_atomic(
        {"status": "COMPLETE"},
        run_root / "run_state.json",
    )

    print("\nSelected epoch:", best_epoch)

    print("Selected macro-AP:", best_score)

    print("Checkpoint replay: PASS")

    print("Saved:", run_root)

    del model
    del optimizer
    del scaler

    gc.collect()

    torch.cuda.empty_cache()

    return summary

def evaluate_saved_ensemble(
    experiment_root,
    seeds=(2026, 2027, 2028),
):

    experiment_root = Path(experiment_root)

    seed_probabilities = []

    reference_ids = None

    reference_y = None

    for seed in seeds:

        seed_root = (
            experiment_root
            / f"seed_{seed}"
        )

        with open(
            seed_root / "summary.json"
        ) as f:

            result = json.load(f)

        assert result["status"] == "COMPLETE"

        path = (
            seed_root
            / "RESTRICTED_selected_validation_predictions.npz"
        )

        with np.load(
            path,
            allow_pickle=False,
        ) as z:

            ids = z["stay_ids"]

            y = z["labels"]

            p = z["probabilities"]

        if reference_ids is None:

            reference_ids = ids.copy()

            reference_y = y.copy()

        index = pd.Index(ids).get_indexer(
            reference_ids
        )

        assert (index >= 0).all()

        assert len(ids) == len(reference_ids)

        assert len(np.unique(ids)) == len(ids)

        assert np.array_equal(
            y[index],
            reference_y,
        )

        seed_probabilities.append(
            p[index].astype(np.float64)
        )

    seed_probabilities = np.stack(
        seed_probabilities,
        axis=0,
    )

    ensemble = seed_probabilities.mean(axis=0)

    metrics = development_metrics(
        reference_y,
        ensemble,
    )

    np.savez_compressed(
        experiment_root
        / "RESTRICTED_ensemble_validation_predictions.npz",

        stay_ids=reference_ids,

        labels=reference_y,

        seed_probabilities=seed_probabilities,

        ensemble_probabilities=ensemble,
    )

    save_json_atomic(
        metrics,
        experiment_root
        / "ensemble_metrics.json",
    )

    return metrics


def configure_runtime(datasets, pooled_data, collate_fn, device, train_counts):
    """Bind authorized, already verified datasets to this recovered engine.
    Call before training; one runtime per process. Full parity is not yet verified.
    """
    global DATASETS, POOLED_DATA, correction_collate, DEVICE, TRAIN_COUNTS
    counts = np.asarray(train_counts, dtype=np.int64)
    if counts.shape != (4,) or (counts <= 0).any() or counts.sum() != 12785:
        raise ValueError("Expected frozen TRAIN class counts")
    if len(datasets['train']) != 12785 or len(datasets['validation']) != 2621:
        raise ValueError("Unexpected matched development cohort sizes")
    DATASETS, POOLED_DATA, correction_collate = datasets, pooled_data, collate_fn
    DEVICE, TRAIN_COUNTS = torch.device(device), counts


def sha256_file(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
