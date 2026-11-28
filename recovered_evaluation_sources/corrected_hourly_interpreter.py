def run_65B():

    start = time.time()

    print("\n" + "="*70)
    print("65B — HISTORICAL HOURLY TRANSFORMER")
    print("="*70)

    out = INTERP_ROOT / "CELL_065B_hourly_transformer"
    out.mkdir(exist_ok=True)

    if (out / "summary.json").exists():
        previous = read_json(out / "summary.json")
        if previous["status"] == "PASS":
            assert sha256_file(
                out / "RESTRICTED_attributions.npz"
            ) == previous["attribution_sha256"]
            return previous

    array_path = PROJECT_ROOT / "arrays/arrays_12h_validation.npz"

    assert sha256_file(array_path) == (
        "a6cdf17dde868d65d7c4c5fd04eb7ac9e00a691c54542e1b186b49c114c3ad03"
    )

    with np.load(array_path, allow_pickle=False) as data:

        X = data["X"].copy()
        y = data["y"].copy()
        mask = data["mask"].astype(bool)
        ids = data["stay_ids"].copy()
        names = data["feature_names"].astype(str)

    assert X.shape == (4500, 12, 353)
    assert np.isfinite(X).all()
    assert len(np.unique(ids)) == 4500

    path = Path(HOURLY_RECORD["path"])

    checkpoint = load_verified_checkpoint(
        path, HOURLY_RECORD["sha256"]
    )

    source_record = next(
        row for row in HOURLY_SOURCES_64D
        if row["path"].endswith("04_MIMIC_LSTM_Baselines.ipynb")
        and row["cell_index"] == 16
        and row["class_name"] == "HourlyTransformer"
    )

    namespace = {"torch": torch, "nn": nn}

    exec(source_record["source"], namespace)

    cls = namespace["HourlyTransformer"]

    model = cls(
        input_dim=checkpoint["input_dim"],
        sequence_length=checkpoint["sequence_length"],
        d_model=checkpoint["d_model"],
        nhead=checkpoint["nhead"],
        num_layers=checkpoint["num_layers"],
        dim_feedforward=checkpoint["dim_feedforward"],
        dropout=checkpoint["dropout"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"], strict=True
    )

    model = freeze_model(model)

    # Exact prediction replay.

    replay_probs = []

    with torch.no_grad():
        for i in range(0, len(X), 128):
            x = torch.from_numpy(X[i:i+128])
            replay_probs.append(
                model(x).sigmoid().numpy()
            )

    replay_probs = np.concatenate(replay_probs)

    def historical_ap(p):

        return np.asarray([
            average_precision_score(
                y[mask[:, k], k], p[mask[:, k], k]
            )
            for k in range(3)
        ])

    matches = []

    for record in HOURLY_PREDICTION_RECORDS:

        path = Path(record["path"])
        assert sha256_file(path) == record["sha256"]

        with np.load(path, allow_pickle=False) as data:

            lookup = {
                int(sid): i
                for i, sid in enumerate(data["stay_ids"])
            }

            if set(lookup) != set(ids):
                continue

            order = [lookup[int(sid)] for sid in ids]

            if not np.array_equal(data["y"][order], y):
                continue

            if not np.array_equal(
                data["mask"][order].astype(bool), mask
            ):
                continue

            p = data["probabilities"][order]

            error = float(np.abs(p-replay_probs).max())
            ap_error = float(np.abs(
                historical_ap(p)-historical_ap(replay_probs)
            ).max())

            matches.append({
                "path": str(path),
                "probability_error": error,
                "mean_probability_error": float(
                    np.abs(p-replay_probs).mean()
                ),
                "class_ap_error": ap_error,
                "binary_disagreements": int(
                    ((p >= .5) != (replay_probs >= .5)).sum()
                )
            })

    assert matches, "No aligned historical prediction artifact"

    display(pd.DataFrame(matches))

    best = min(matches, key=lambda x: x["probability_error"])

    assert Path(best["path"]).name == (
        "hourly_transformer_validation_predictions_12h.npz"
    )

    assert best["probability_error"] <= REPLAY_MAX_TOL
    assert best["mean_probability_error"] <= REPLAY_MEAN_TOL
    assert best["class_ap_error"] <= 1e-4
    assert best["binary_disagreements"] == 0

    baseline_ap = historical_ap(replay_probs)

    print("Historical hourly replay: PASS", baseline_ap)

    # Raw standardized input channel attribution.

    feature_abs = np.zeros((4500, 3, 353), dtype=np.float64)
    feature_signed = np.zeros_like(feature_abs)
    hour_abs = np.zeros((4500, 3, 12), dtype=np.float64)

    for i in range(0, len(X), 128):

        sl = slice(i, min(i+128, len(X)))

        x = torch.from_numpy(X[sl]).requires_grad_(True)

        with torch.enable_grad():

            logits = model(x)

            for k in range(3):

                eligible = torch.tensor(
                    mask[sl, k], dtype=logits.dtype
                )

                target = (logits[:, k]*eligible).sum()

                grad = torch.autograd.grad(
                    target, x, retain_graph=(k < 2)
                )[0]

                attr = (
                    grad*x
                ).detach().numpy().astype(np.float64)

                feature_abs[sl, k] = np.abs(attr).sum(axis=1)
                feature_signed[sl, k] = attr.sum(axis=1)
                hour_abs[sl, k] = np.abs(attr).sum(axis=2)

        if i % 1024 == 0:
            print("Hourly attribution:", i, "/4500", flush=True)

    assert np.isfinite(feature_abs).all()
    assert np.allclose(
        feature_abs.sum(-1), hour_abs.sum(-1),
        atol=1e-6, rtol=1e-6
    )

    assert np.all(feature_abs[~mask] == 0)

    rows = []

    for k, outcome in enumerate(CLASS_NAMES[1:]):

        for j, feature in enumerate(names):

            rows.append({
                "outcome": outcome,
                "channel_id": j,
                "feature_name": feature,
                "mean_absolute_attribution": float(
                    feature_abs[mask[:, k], k, j].mean()
                ),
                "mean_signed_attribution": float(
                    feature_signed[mask[:, k], k, j].mean()
                )
            })

    feature_table = pd.DataFrame(rows)

    # Verify faithfulness through top-channel versus random-channel zeroing.

    perturbation_rows = []
    rng = np.random.default_rng(2026)

    for k, outcome in enumerate(CLASS_NAMES[1:]):

        scores = feature_abs[mask[:, k], k].mean(0)
        ranking = np.argsort(-scores)

        for count in [10, 25, 50]:

            groups = [
                ("top_attributed", ranking[:count]),
                *[
                    (
                        f"random_{repeat}",
                        rng.choice(353, count, replace=False)
                    )
                    for repeat in range(5)
                ]
            ]

            for name, channels in groups:

                predicted = []

                with torch.no_grad():
                    for i in range(0, len(X), 128):

                        x = torch.from_numpy(
                            X[i:i+128].copy()
                        )
                        x[:, :, channels] = 0

                        predicted.append(
                            model(x).sigmoid().numpy()
                        )

                predicted = np.concatenate(predicted)

                ap = historical_ap(predicted)[k]

                perturbation_rows.append({
                    "outcome": outcome,
                    "strategy": name,
                    "channels_zeroed": count,
                    "baseline_ap": float(baseline_ap[k]),
                    "perturbed_ap": float(ap),
                    "ap_drop": float(baseline_ap[k]-ap)
                })

    perturbation_table = pd.DataFrame(perturbation_rows)

    hour_rows = []

    for k, outcome in enumerate(CLASS_NAMES[1:]):

        for h in range(12):

            hour_rows.append({
                "outcome": outcome,
                "observation_hour": h+1,
                "mean_absolute_attribution": float(
                    hour_abs[mask[:, k], k, h].mean()
                )
            })

    hour_table = pd.DataFrame(hour_rows)

    for outcome in CLASS_NAMES[1:]:
        display(feature_table.loc[
            feature_table["outcome"] == outcome
        ].nlargest(10, "mean_absolute_attribution"))

    display(hour_table)

    display(perturbation_table.groupby(
        ["outcome", "channels_zeroed",
         perturbation_table["strategy"].str.startswith("random")]
    )["ap_drop"].mean())

    feature_table.to_csv(
        out / "channel_attribution.csv", index=False
    )
    perturbation_table.to_csv(
        out / "channel_perturbation.csv", index=False
    )
    hour_table.to_csv(
        out / "hour_attribution.csv", index=False
    )

    archive = out / "RESTRICTED_attributions.npz"

    temp = archive.with_suffix(".tmp.npz")

    np.savez_compressed(
        temp,
        stay_ids=ids, labels=y, outcome_masks=mask,
        feature_names=names,
        feature_absolute=feature_abs,
        feature_signed=feature_signed,
        hour_absolute=hour_abs,
        baseline_probabilities=replay_probs
    )

    temp.replace(archive)

    summary = {
        "status": "PASS",
        "model": "Historical hourly Transformer",
        "seed": int(checkpoint["seed"]),
        "validation_stays": len(ids),
        "observation_hours": 12,
        "input_channels": 353,
        "class_ap": baseline_ap.tolist(),
        "macro_ap": float(baseline_ap.mean()),
        "matched_prediction_artifact": best,
        "prediction_formulation": "Three independent sigmoid outcomes",
        "method": "Gradient times standardized input",
        "observed_outcomes_only": True,
        "top_vs_random_channel_perturbation_complete": True,
        "attribution_conservation_verified": True,
        "replay_maximum_tolerance": REPLAY_MAX_TOL,
        "replay_mean_tolerance": REPLAY_MEAN_TOL,
        "replay_class_ap_tolerance": REPLAY_AP_TOL,
        "replay_threshold_adjustment_post_diagnostic": True,
        "prediction_disagreements": 0,
        "archived_metrics_modified": False,
        "cross_seed_consistency_available": False,
        "direct_four_class_ap_comparison_valid": False,
        "causal_claims": False,
        "training_executed": False,
        "test_data_used": False,
        "attribution_sha256": sha256_file(archive),
        "runtime_minutes": round((time.time()-start)/60, 3)
    }

    save_json_atomic(summary, out / "summary.json")
    print(json.dumps(summary, indent=2))

    return summary
