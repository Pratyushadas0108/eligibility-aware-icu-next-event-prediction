"""Recovered STraTS engine; authorized frozen triplet manifests required."""
import gc, json, time, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler
from src.models.matched_strats import MatchedSTraTS
from src.training.v4_training import sha256_file, save_json_atomic
from src.training.moment_full_training import full_moment_metrics, read_json

def configure_runtime(datasets, config_path, output_root, *, expected_config_hash, expected_model_hash):
    global CELL_28_PASS, STRATS_CONFIG_PATH, STRATS_CONFIG_HASH, MODEL_FILE_28, MODEL_HASH_28, STRATS_CONFIG, STRATS_TRAIN_ROOT, STRATS_DATASETS, STRATS_VAL_LOADER, STRATS_PARAMETER_COUNT
    STRATS_CONFIG_PATH=Path(config_path)
    STRATS_CONFIG_HASH=sha256_file(STRATS_CONFIG_PATH)
    MODEL_FILE_28=Path(__file__).resolve().parents[1]/'models'/'matched_strats.py'
    MODEL_HASH_28=sha256_file(MODEL_FILE_28)
    if STRATS_CONFIG_HASH != expected_config_hash or MODEL_HASH_28 != expected_model_hash:
        raise ValueError('Frozen source/config hash mismatch')
    STRATS_CONFIG=read_json(STRATS_CONFIG_PATH)
    STRATS_TRAIN_ROOT=Path(output_root)
    STRATS_TRAIN_ROOT.mkdir(parents=True,exist_ok=True)
    STRATS_DATASETS=datasets
    if len(datasets['train']) != 12785 or len(datasets['validation']) != 2621:
        raise ValueError('Incorrect matched cohort')
    STRATS_VAL_LOADER=DataLoader(datasets['validation'],batch_size=STRATS_CONFIG['batch_size'],shuffle=False,collate_fn=strats_collate)
    STRATS_PARAMETER_COUNT=sum(p.numel() for p in MatchedSTraTS(STRATS_CONFIG).parameters() if p.requires_grad)
    if STRATS_PARAMETER_COUNT != 307376: raise ValueError('Unexpected parameter count')
    CELL_28_PASS=True

class STRATSDataset(Dataset):

    def __init__(self, manifest, split):

        self.records = manifest.loc[
            manifest["split"] == split
        ].reset_index(drop=True)

        self.shards = []
        self.entries = []
        self.stay_ids = []
        self.labels = []
        self.shard_indices = []

        for shard_index, row in self.records.iterrows():

            path = Path(row["path"])

            assert path.is_file()
            assert sha256_file(path) == row["sha256"]

            with np.load(path, allow_pickle=False) as data:

                shard = {
                    key: data[key].copy()
                    for key in [
                        "stay_ids", "labels", "offsets",
                        "sequence_lengths",
                        "values", "times", "varis"
                    ]
                }

            ids = shard["stay_ids"]
            lengths = shard["sequence_lengths"]
            offsets = shard["offsets"]

            assert len(offsets) == len(ids) + 1
            assert offsets[0] == 0
            assert np.array_equal(np.diff(offsets), lengths)
            assert (lengths >= 1).all()
            assert (lengths <= 512).all()

            assert len(shard["values"]) == offsets[-1]
            assert len(shard["times"]) == offsets[-1]
            assert len(shard["varis"]) == offsets[-1]

            assert np.isfinite(shard["values"]).all()
            assert np.isfinite(shard["times"]).all()

            assert (shard["varis"] >= 1).all()
            assert (shard["varis"] < 191).all()

            self.shards.append(shard)

            indices = []

            for local_index in range(len(ids)):

                indices.append(len(self.entries))

                self.entries.append(
                    (shard_index, local_index)
                )

            self.shard_indices.append(
                np.asarray(indices, dtype=np.int64)
            )

            self.stay_ids.extend(ids.tolist())
            self.labels.extend(shard["labels"].tolist())

        self.stay_ids = np.asarray(
            self.stay_ids, dtype=np.int64
        )

        self.labels = np.asarray(
            self.labels, dtype=np.int64
        )

        assert len(np.unique(self.stay_ids)) == len(self)

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):

        si, li = self.entries[index]

        shard = self.shards[si]

        a = int(shard["offsets"][li])
        b = int(shard["offsets"][li + 1])

        return {
            "values": shard["values"][a:b],
            "times": shard["times"][a:b],
            "varis": shard["varis"][a:b],
            "label": int(shard["labels"][li]),
            "stay_id": int(shard["stay_ids"][li])
        }

def strats_collate(items):

    n = len(items)
    length = max(len(item["values"]) for item in items)

    values = torch.zeros(n, length, dtype=torch.float32)
    times = torch.zeros_like(values)

    varis = torch.zeros(n, length, dtype=torch.long)
    mask = torch.zeros(n, length, dtype=torch.bool)

    for i, item in enumerate(items):

        m = len(item["values"])

        values[i, :m] = torch.as_tensor(item["values"])
        times[i, :m] = torch.as_tensor(item["times"])
        varis[i, :m] = torch.as_tensor(
            item["varis"], dtype=torch.long
        )

        mask[i, :m] = True

    return {
        "values": values,
        "times": times,
        "varis": varis,
        "obs_mask": mask,
        "labels": torch.tensor(
            [item["label"] for item in items],
            dtype=torch.long
        ),
        "stay_ids": torch.tensor(
            [item["stay_id"] for item in items],
            dtype=torch.long
        )
    }

class STRATSBatchSampler(Sampler):

    def __init__(
        self, dataset, batch_size, seed, epoch
    ):

        self.dataset = dataset
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = epoch

    def __iter__(self):

        rng = np.random.default_rng(
            self.seed + self.epoch * 100003
        )

        shards = rng.permutation(
            len(self.dataset.shard_indices)
        )

        order = np.concatenate([
            rng.permutation(
                self.dataset.shard_indices[si]
            )
            for si in shards
        ])

        assert len(np.unique(order)) == len(self.dataset)

        for start in range(
            0, len(order), self.batch_size
        ):

            yield order[
                start:start + self.batch_size
            ].tolist()

    def __len__(self):

        return (
            len(self.dataset) + self.batch_size - 1
        ) // self.batch_size

def strats_set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def strats_forward(model, batch, device):

    return model(
        values=batch["values"].to(device),
        times=batch["times"].to(device),
        varis=batch["varis"].to(device),
        obs_mask=batch["obs_mask"].to(device)
    )

@torch.no_grad()
def evaluate_strats(model, device):

    model.eval()

    probabilities = []
    ids = []
    labels = []

    for batch in STRATS_VAL_LOADER:

        logits = strats_forward(
            model, batch, device
        )

        probs = torch.softmax(
            logits.float(), dim=1
        ).cpu().numpy()

        probabilities.append(probs)
        ids.append(batch["stay_ids"].numpy())
        labels.append(batch["labels"].numpy())

    probabilities = np.concatenate(probabilities)
    ids = np.concatenate(ids)
    labels = np.concatenate(labels)

    assert len(ids) == 2621
    assert len(np.unique(ids)) == 2621
    assert np.isfinite(probabilities).all()

    assert np.allclose(
        probabilities.sum(axis=1), 1.0, atol=1e-6
    )

    return {
        "stay_ids": ids,
        "labels": labels,
        "probabilities": probabilities,
        "metrics": full_moment_metrics(
            labels, probabilities
        )
    }

def strats_atomic_torch_save(obj, path):

    path = Path(path)
    temp = path.with_suffix(".tmp.pt")

    torch.save(obj, temp)
    temp.replace(path)

def train_strats(seed):

    assert CELL_28_PASS
    assert seed in STRATS_CONFIG["seeds"]

    assert torch.cuda.is_available(), (
        "Select a GPU runtime for STraTS training."
    )

    assert sha256_file(
        STRATS_CONFIG_PATH
    ) == STRATS_CONFIG_HASH

    assert sha256_file(
        MODEL_FILE_28
    ) == MODEL_HASH_28

    device = torch.device("cuda")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    config = STRATS_CONFIG

    run_root = (
        STRATS_TRAIN_ROOT / f"seed_{seed}"
    )

    run_root.mkdir(exist_ok=True)

    summary_path = run_root / "summary.json"
    best_path = run_root / "selected_model.pt"
    latest_path = run_root / "latest_training_state.pt"

    pred_path = (
        run_root / "RESTRICTED_validation_predictions.npz"
    )

    if summary_path.is_file():

        existing = read_json(summary_path)

        if existing.get("status") == "COMPLETE":

            assert existing["config_sha256"] == STRATS_CONFIG_HASH
            assert existing["model_source_sha256"] == MODEL_HASH_28

            assert sha256_file(best_path) == (
                existing["checkpoint_sha256"]
            )

            assert sha256_file(pred_path) == (
                existing["prediction_sha256"]
            )

            print("Already completed:", seed)

            return existing

    strats_set_seed(seed)

    model = MatchedSTraTS(config).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"]
    )

    start_epoch = 1
    best_ap = -float("inf")
    best_epoch = 0
    wait = 0
    history = []

    if latest_path.is_file():

        # Only load checkpoints generated by this run.
        state = torch.load(
            latest_path,
            map_location=device,
            weights_only=True
        )

        assert state["seed"] == seed
        assert state["config_sha256"] == STRATS_CONFIG_HASH
        assert state["model_source_sha256"] == MODEL_HASH_28

        model.load_state_dict(
            state["model_state_dict"],
            strict=True
        )

        optimizer.load_state_dict(
            state["optimizer_state_dict"]
        )

        start_epoch = state["epoch"] + 1
        best_ap = state["best_ap"]
        best_epoch = state["best_epoch"]
        wait = state["wait"]
        history = state["history"]

        print(
            f"RESUME seed {seed} | "
            f"Next epoch {start_epoch}"
        )

        del state

    run_start = time.time()

    print("\n" + "=" * 70)
    print("STRATS TRAINING | SEED:", seed)
    print("GPU:", torch.cuda.get_device_name(0))
    print("=" * 70)

    last_epoch = start_epoch - 1

    if wait < config["patience"]:

        for epoch in range(
            start_epoch, config["maximum_epochs"] + 1
        ):

            strats_set_seed(seed + epoch * 100003)

            sampler = STRATSBatchSampler(
                STRATS_DATASETS["train"],
                config["batch_size"],
                seed,
                epoch
            )

            loader = DataLoader(
                STRATS_DATASETS["train"],
                batch_sampler=sampler,
                collate_fn=strats_collate,
                num_workers=0
            )

            model.train()

            total_loss = 0.0
            processed = 0

            for step, batch in enumerate(loader, start=1):

                optimizer.zero_grad(set_to_none=True)

                logits = strats_forward(
                    model, batch, device
                )

                labels = batch["labels"].to(device)

                loss = F.cross_entropy(logits, labels)

                assert torch.isfinite(loss)

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    config["gradient_clip"],
                    error_if_nonfinite=True
                )

                optimizer.step()

                processed += len(labels)
                total_loss += loss.item() * len(labels)

                if step % 100 == 0:

                    print(
                        f"Epoch {epoch:02d} | "
                        f"{processed:,}/12,785 TRAIN",
                        flush=True
                    )

            assert processed == 12785

            result = evaluate_strats(model, device)

            metrics = result["metrics"]
            ap = float(metrics["macro_ap"])

            assert np.isfinite(ap)

            improved = ap > best_ap

            if improved:

                best_ap = ap
                best_epoch = epoch
                wait = 0

                strats_atomic_torch_save({
                    "model_state_dict": model.state_dict(),
                    "seed": seed,
                    "best_epoch": epoch,
                    "best_macro_ap": best_ap,
                    "config_sha256": STRATS_CONFIG_HASH,
                    "model_source_sha256": MODEL_HASH_28
                }, best_path)

                temp_pred = pred_path.with_suffix(".tmp.npz")

                np.savez_compressed(
                    temp_pred,
                    stay_ids=result["stay_ids"],
                    labels=result["labels"],
                    probabilities=result["probabilities"]
                )

                temp_pred.replace(pred_path)

            else:
                wait += 1

            history.append({
                "epoch": epoch,
                "train_loss": total_loss / processed,
                "validation_macro_ap": ap,
                "ventilation_ap": float(metrics["class_AP"][2]),
                "vasopressor_ap": float(metrics["class_AP"][3]),
                "selected_best": bool(improved)
            })

            strats_atomic_torch_save({
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "seed": seed,
                "epoch": epoch,
                "best_ap": best_ap,
                "best_epoch": best_epoch,
                "wait": wait,
                "history": history,
                "config_sha256": STRATS_CONFIG_HASH,
                "model_source_sha256": MODEL_HASH_28
            }, latest_path)

            pd.DataFrame(history).to_csv(
                run_root / "training_history.csv",
                index=False
            )

            last_epoch = epoch

            print(
                f"Epoch {epoch:02d} | "
                f"loss={total_loss / processed:.6f} | "
                f"AP={ap:.6f} | "
                f"vent_AP={metrics['class_AP'][2]:.6f} | "
                f"vaso_AP={metrics['class_AP'][3]:.6f} | "
                f"{'BEST' if improved else ''}",
                flush=True
            )

            if wait >= config["patience"]:

                print("Early stopping at epoch", epoch)
                break

    # Reload the selected model and verify predictions.

    selected = torch.load(
        best_path,
        map_location=device,
        weights_only=True
    )

    assert selected["best_epoch"] == best_epoch
    assert selected["config_sha256"] == STRATS_CONFIG_HASH

    model.load_state_dict(
        selected["model_state_dict"],
        strict=True
    )

    replay = evaluate_strats(model, device)

    with np.load(pred_path, allow_pickle=False) as data:

        assert np.array_equal(
            data["stay_ids"], replay["stay_ids"]
        )

        assert np.array_equal(
            data["labels"], replay["labels"]
        )

        replay_error = float(
            np.abs(
                data["probabilities"]
                - replay["probabilities"]
            ).max()
        )

    assert replay_error <= 1e-4

    assert abs(
        replay["metrics"]["macro_ap"] - best_ap
    ) <= 1e-4

    summary = {
        "status": "COMPLETE",
        "experiment_id": "B03",
        "model": "STraTS adaptation",
        "seed": seed,
        "initialization": "random",
        "best_epoch": best_epoch,
        "epochs_completed": last_epoch,
        "best_macro_ap": best_ap,
        "metrics": replay["metrics"],
        "parameters": STRATS_PARAMETER_COUNT,
        "checkpoint_replay_error": replay_error,
        "checkpoint_sha256": sha256_file(best_path),
        "prediction_sha256": sha256_file(pred_path),
        "config_sha256": STRATS_CONFIG_HASH,
        "model_source_sha256": MODEL_HASH_28,
        "candidate_mask_used": False,
        "test_used": False,
        "current_session_runtime_minutes":
            round((time.time() - run_start) / 60, 3)
    }

    save_json_atomic(summary, summary_path)

    del model, optimizer, selected

    gc.collect()
    torch.cuda.empty_cache()

    print("\nSELECTED STRATS SEED RESULT")
    print(json.dumps(summary, indent=2))

    return summary