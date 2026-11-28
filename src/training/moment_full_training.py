"""Original full MOMENT training functions with explicit runtime binding. Requires authorized grid data and original public weights/config."""
import gc, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score
from src.training.v4_training import sha256_file, save_json_atomic, save_checkpoint_atomic as save_torch_atomic, set_experiment_seed as set_seed
from src.models.moment_adapter import make_moment_model as _make_model

def read_json(path):
    return json.loads(Path(path).read_text())

def configure_runtime(grid_data, config_path, output_root, device, public_model_root, public_config):
    global GRID_DATA, B02_FULL_CONFIG, CONFIG_HASH, DEVICE, RUN_ROOT, SEEDS, make_moment_model
    config_path = Path(config_path)
    config = read_json(config_path)
    if config['channels'] != 146 or config['time_bins'] != 48 or config['seeds'] != [2026,2027,2028]:
        raise ValueError('Unexpected frozen MOMENT configuration')
    for split, n in [('train',12785),('validation',2621)]:
        data=grid_data[split]
        if data['X'].shape != (n,146,48) or len(data['labels']) != n or not np.isfinite(data['X']).all():
            raise ValueError('Grid shape or values invalid')
    GRID_DATA, B02_FULL_CONFIG = grid_data, config
    CONFIG_HASH, DEVICE, RUN_ROOT, SEEDS = sha256_file(config_path), torch.device(device), Path(output_root), tuple(config['seeds'])
    make_moment_model = lambda initialization, seed: _make_model(initialization, seed, public_model_root=public_model_root, public_config=public_config)

def full_moment_metrics(labels, probabilities):

    labels = np.asarray(

        labels,

        dtype=np.int64,
    )

    probabilities = np.asarray(

        probabilities,

        dtype=np.float64,
    )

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

    predicted = probabilities.argmax(axis=1)

    one_hot = np.eye(4)[labels]

    return {

        "macro_ap": float(

            average_precision_score(

                one_hot,

                probabilities,

                average="macro",
            )
        ),

        "accuracy": float(

            accuracy_score(

                labels,

                predicted,
            )
        ),

        "balanced_accuracy": float(

            balanced_accuracy_score(

                labels,

                predicted,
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

            np.mean(

                np.sum(

                    (probabilities - one_hot) ** 2,

                    axis=1,
                )
            )
        ),

        "class_AP":

            average_precision_score(

                one_hot,

                probabilities,

                average=None,

            ).tolist(),

        "class_precision":

            precision_score(

                labels,

                predicted,

                labels=[0, 1, 2, 3],

                average=None,

                zero_division=0,

            ).tolist(),

        "class_recall":

            recall_score(

                labels,

                predicted,

                labels=[0, 1, 2, 3],

                average=None,

                zero_division=0,

            ).tolist(),
    }

def full_moment_forward(model, x):

    assert x.shape[1:] == (146, 48)

    mask = torch.ones(

        x.shape[0],

        48,

        dtype=torch.long,

        device=x.device,
    )

    result = model(

        x_enc=x,

        input_mask=mask,

        reduction="concat",
    )

    logits = result.logits

    assert logits.shape == (

        x.shape[0], 4
    )

    return logits

@torch.inference_mode()
def evaluate_full_moment(model):

    model.eval()

    X = GRID_DATA["validation"]["X"]

    y = GRID_DATA["validation"]["labels"]

    predictions = []

    batch_size = B02_FULL_CONFIG[

        "micro_batch_size"
    ]

    for start in range(

        0, len(y), batch_size
    ):

        stop = min(

            start + batch_size,

            len(y),
        )

        x = torch.from_numpy(

            X[start:stop]

        ).to(DEVICE)

        logits = full_moment_forward(

            model,

            x,
        )

        probs = torch.softmax(

            logits.float(),

            dim=1,
        )

        predictions.append(

            probs.cpu().numpy()
        )

    probabilities = np.concatenate(

        predictions,

        axis=0,
    )

    metrics = full_moment_metrics(

        y,

        probabilities,
    )

    return probabilities, metrics

def train_full_moment(experiment_id, seed):

    assert experiment_id in [

        "B02-B",

        "B02-C",
    ]

    assert seed in SEEDS

    initialization = B02_FULL_CONFIG[

        "experiments"

    ][experiment_id]

    run_root = (

        RUN_ROOT

        / experiment_id

        / f"seed_{seed}"
    )

    run_root.mkdir(

        parents=True,

        exist_ok=True,
    )

    summary_path = run_root / "summary.json"

    latest_path = (

        run_root / "latest_training_state.pt"
    )

    selected_path = (

        run_root / "selected_model.pt"
    )

    prediction_path = (

        run_root

        / "RESTRICTED_validation_predictions.npz"
    )

    # Preserve completed experiments.

    if summary_path.exists():

        saved_result = read_json(summary_path)

        if saved_result["status"] == "COMPLETE":

            assert saved_result["config_sha256"] == (

                CONFIG_HASH
            )

            assert sha256_file(selected_path) == (

                saved_result["checkpoint_sha256"]
            )

            assert sha256_file(prediction_path) == (

                saved_result["prediction_sha256"]
            )

            print(

                experiment_id,

                seed,

                "already completed — REUSED"
            )

            return saved_result

    gc.collect()
    torch.cuda.empty_cache()

    model = make_moment_model(

        initialization,

        seed,

    ).to(DEVICE)

    optimizer = torch.optim.AdamW(

        model.parameters(),

        lr=B02_FULL_CONFIG["learning_rate"],

        weight_decay=B02_FULL_CONFIG["weight_decay"],
    )

    X = GRID_DATA["train"]["X"]

    y = GRID_DATA["train"]["labels"]

    n = len(y)

    micro_batch_size = B02_FULL_CONFIG[

        "micro_batch_size"
    ]

    effective_batch_size = B02_FULL_CONFIG[

        "effective_batch_size"
    ]

    start_epoch = 1

    best_epoch = 0

    best_ap = -float("inf")

    best_state = None

    patience_counter = 0

    history = []

    # --------------------------------------------------------
    # 5. EPOCH-LEVEL RECOVERY
    # --------------------------------------------------------

    if latest_path.exists():

        state = torch.load(

            latest_path,

            map_location="cpu",

            weights_only=True,
        )

        assert state["config_sha256"] == (

            CONFIG_HASH
        )

        assert state["seed"] == seed

        assert state["experiment_id"] == (

            experiment_id
        )

        model.load_state_dict(

            state["model_state_dict"],

            strict=True,
        )

        optimizer.load_state_dict(

            state["optimizer_state_dict"]
        )

        best_state = state[

            "best_model_state_dict"
        ]

        best_ap = state["best_ap"]

        best_epoch = state["best_epoch"]

        patience_counter = state["patience_counter"]

        history = state["history"]

        start_epoch = state["epoch"] + 1

        print(

            f"\nResuming {experiment_id} "

            f"seed {seed} at epoch {start_epoch}"
        )

        del state

    print("\n" + "=" * 70)

    print("Experiment:", experiment_id)

    print("Initialization:", initialization)

    print("Seed:", seed)

    print("Micro-batch:", micro_batch_size)

    print("Effective batch:", effective_batch_size)

    print("=" * 70)

    # --------------------------------------------------------
    # 6. FULL TRAINING LOOP
    # --------------------------------------------------------

    for epoch in range(

        start_epoch,

        B02_FULL_CONFIG["maximum_epochs"] + 1,
    ):

        if patience_counter >= (

            B02_FULL_CONFIG["early_stopping_patience"]
        ):

            break

        epoch_start = time.time()

        epoch_seed = seed * 1000 + epoch

        set_seed(epoch_seed)

        rng = np.random.default_rng(

            epoch_seed
        )

        permutation = rng.permutation(n)

        assert len(np.unique(permutation)) == n

        model.train()

        total_loss = 0.0

        total_examples = 0

        optimizer_steps = 0

        # Each effective batch produces one optimizer step.
        # The final incomplete batch is normalized by its
        # actual number of examples.

        for group_start in range(

            0,

            n,

            effective_batch_size,
        ):

            group_indices = permutation[

                group_start:

                group_start + effective_batch_size
            ]

            group_size = len(group_indices)

            optimizer.zero_grad(

                set_to_none=True
            )

            for micro_start in range(

                0,

                group_size,

                micro_batch_size,
            ):

                indices = group_indices[

                    micro_start:

                    micro_start + micro_batch_size
                ]

                batch_x = torch.from_numpy(

                    X[indices]

                ).to(DEVICE)

                batch_y = torch.from_numpy(

                    y[indices].astype(np.int64)

                ).to(DEVICE)

                logits = full_moment_forward(

                    model,

                    batch_x,
                )

                loss_sum = F.cross_entropy(

                    logits,

                    batch_y,

                    reduction="sum",
                )

                assert torch.isfinite(loss_sum)

                # Sample-weighted gradient accumulation.

                scaled_loss = loss_sum / group_size

                scaled_loss.backward()

                total_loss += float(

                    loss_sum.detach().item()
                )

                total_examples += len(indices)

                del batch_x, batch_y

                del logits, loss_sum, scaled_loss

            torch.nn.utils.clip_grad_norm_(

                model.parameters(),

                max_norm=1.0,

                error_if_nonfinite=True,
            )

            optimizer.step()

            optimizer_steps += 1

            if optimizer_steps % 100 == 0:

                print(

                    f"  Epoch {epoch:02d} | "

                    f"{total_examples:,}/{n:,} "

                    "TRAIN examples",
                    flush=True,
                )

        assert total_examples == n

        # ----------------------------------------------------
        # 7. VALIDATION AND CHECKPOINT SELECTION
        # ----------------------------------------------------

        probabilities, metrics = (

            evaluate_full_moment(model)
        )

        ap = metrics["macro_ap"]

        improved = ap > best_ap

        if improved:

            best_ap = ap

            best_epoch = epoch

            patience_counter = 0

            best_state = {

                k: v.detach().cpu().clone()

                for k, v

                in model.state_dict().items()
            }

        else:

            patience_counter += 1

        row = {

            "epoch": epoch,

            "train_loss": total_loss / n,

            "macro_ap": ap,

            "ventilation_ap":
                metrics["class_AP"][2],

            "vasopressor_ap":
                metrics["class_AP"][3],

            "balanced_accuracy":
                metrics["balanced_accuracy"],

            "macro_f1":
                metrics["macro_f1"],

            "optimizer_steps":
                optimizer_steps,

            "improved": improved,

            "epoch_seconds":
                time.time() - epoch_start,
        }

        history.append(row)

        # Save the latest completed epoch atomically.

        save_torch_atomic(

            {

                "experiment_id": experiment_id,

                "seed": seed,

                "epoch": epoch,

                "config_sha256": CONFIG_HASH,

                "model_state_dict":
                    model.state_dict(),

                "optimizer_state_dict":
                    optimizer.state_dict(),

                "best_model_state_dict":
                    best_state,

                "best_epoch": best_epoch,

                "best_ap": best_ap,

                "patience_counter":
                    patience_counter,

                "history": history,
            },

            latest_path,
        )

        pd.DataFrame(history).to_csv(

            run_root / "training_history.csv",

            index=False,
        )

        print(

            f"Epoch {epoch:02d} | "

            f"loss={row['train_loss']:.6f} | "

            f"AP={ap:.6f} | "

            f"vent_AP={row['ventilation_ap']:.6f} | "

            f"vaso_AP={row['vasopressor_ap']:.6f} | "

            f"{'BEST' if improved else ''}",

            flush=True,
        )

        if patience_counter >= (

            B02_FULL_CONFIG["early_stopping_patience"]
        ):

            print("Early stopping at epoch", epoch)

            break

    # --------------------------------------------------------
    # 8. RESTORE SELECTED MODEL
    # --------------------------------------------------------

    assert best_state is not None

    model.load_state_dict(

        best_state,

        strict=True,
    )

    probabilities, metrics = (

        evaluate_full_moment(model)
    )

    assert abs(

        metrics["macro_ap"] - best_ap

    ) <= 1e-6

    save_torch_atomic(

        {

            "model_state_dict": best_state,

            "experiment_id": experiment_id,

            "seed": seed,

            "initialization": initialization,

            "best_epoch": best_epoch,

            "best_macro_ap": best_ap,

            "config_sha256": CONFIG_HASH,
        },

        selected_path,
    )

    # Replay checkpoint using the same model architecture.

    selected_state = torch.load(

        selected_path,

        map_location="cpu",

        weights_only=True,
    )

    model.load_state_dict(

        selected_state["model_state_dict"],

        strict=True,
    )

    replay_probs, replay_metrics = (

        evaluate_full_moment(model)
    )

    replay_error = float(

        np.max(

            np.abs(

                probabilities - replay_probs
            )
        )
    )

    assert replay_error <= 1e-6

    temporary_prediction = (

        run_root

        / "RESTRICTED_predictions.tmp.npz"
    )

    np.savez_compressed(

        temporary_prediction,

        probabilities=probabilities,

        stay_ids=GRID_DATA[
            "validation"
        ]["stay_ids"],

        labels=GRID_DATA[
            "validation"
        ]["labels"],
    )

    temporary_prediction.replace(

        prediction_path
    )

    summary = {

        "status": "COMPLETE",

        "experiment_id": experiment_id,

        "seed": seed,

        "initialization": initialization,

        "best_epoch": best_epoch,

        "epochs_completed": len(history),

        "best_macro_ap": best_ap,

        "metrics": metrics,

        "trainable_parameters": 35636420,

        "total_parameters": 35636420,

        "checkpoint_replay_error":
            replay_error,

        "checkpoint_sha256":
            sha256_file(selected_path),

        "prediction_sha256":
            sha256_file(prediction_path),

        "config_sha256": CONFIG_HASH,

        "effective_batch_size":
            effective_batch_size,

        "test_used": False,
    }

    save_json_atomic(

        summary,

        summary_path,
    )

    print("\nSELECTED SEED RESULT")

    print(json.dumps(summary, indent=2))

    del model, optimizer, best_state

    del selected_state

    gc.collect()
    torch.cuda.empty_cache()

    return summary
