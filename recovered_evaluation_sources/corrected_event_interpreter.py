def interpret_event_transformer(
    name, output_root, factories, checkpoints,
    archived_ids, labels, archived_probs,
    projection_name, components, expected_ap
):

    start = time.time()
    output_root.mkdir(parents=True, exist_ok=True)

    if (output_root / "summary.json").exists():
        previous = read_json(output_root / "summary.json")
        if previous["status"] == "PASS":
            archive = output_root / "RESTRICTED_attributions.npz"
            assert sha256_file(archive) == previous["attribution_sha256"]
            print(name, "ALREADY COMPLETE")
            return previous

    n = len(archived_ids)
    s = len(factories)
    c = len(components)
    f = VOCAB_SIZES["feature_vocabulary"]

    assert n == 2621
    assert len(np.unique(archived_ids)) == n

    lookup = {
        int(sid): i for i, sid in enumerate(archived_ids)
    }

    component_abs = np.zeros((s, n, 3, c), dtype=np.float64)
    component_signed = np.zeros_like(component_abs)

    feature_abs = np.zeros((s, n, 3, f), dtype=np.float64)
    feature_signed = np.zeros_like(feature_abs)
    feature_counts = np.zeros((n, f), dtype=np.int32)

    baseline_probs = np.full((s, n, 4), np.nan)
    perturbed_probs = np.full((s, n, c, 4), np.nan)

    for seed_index, (factory, checkpoint) in enumerate(
        zip(factories, checkpoints)
    ):

        model = factory()
        model.load_state_dict(
            checkpoint["model_state_dict"], strict=True
        )
        model = freeze_model(model)

        projection = getattr(model, projection_name)
        processed = np.zeros(n, dtype=bool)

        # Verify archived prediction reproduction before attribution.

        with torch.no_grad():
            for batch in VAL_LOADER:
                idx = np.asarray([
                    lookup[int(x)]
                    for x in batch["audit_stay_ids"].numpy()
                ])
                assert np.array_equal(
                    batch["labels"].numpy(), labels[idx]
                )
                logits = model(corrected_inputs(batch))
                baseline_probs[seed_index, idx] = (
                    logits.softmax(1).numpy()
                )

        replay_error = float(np.max(np.abs(
            baseline_probs[seed_index] - archived_probs[seed_index]
        )))

        assert replay_error <= REPLAY_MAX_TOL, replay_error

        replay_mean_error = float(np.abs(
            baseline_probs[seed_index] - archived_probs[seed_index]
        ).mean())

        assert replay_mean_error <= REPLAY_MEAN_TOL

        replay_class_ap_error = max(
            abs(
                average_precision_score(
                    labels == k, baseline_probs[seed_index, :, k]
                )
                - average_precision_score(
                    labels == k, archived_probs[seed_index, :, k]
                )
            )
            for k in range(4)
        )

        assert replay_class_ap_error <= REPLAY_AP_TOL

        assert np.array_equal(
            baseline_probs[seed_index].argmax(1),
            archived_probs[seed_index].argmax(1)
        )

        print(
            name, "Seed", SEEDS[seed_index],
            "| Prediction replay PASS:", replay_error,
            flush=True
        )

        for batch_number, batch in enumerate(VAL_LOADER, 1):

            inputs = corrected_inputs(batch)
            idx = np.asarray([
                lookup[int(x)]
                for x in batch["audit_stay_ids"].numpy()
            ])

            assert not processed[idx].any()

            valid = inputs["valid_event_mask"].numpy()
            features = inputs["feature_ids"].numpy()
            capture = {}

            if seed_index == 0:
                for i, position in enumerate(idx):
                    feature_counts[position] = np.bincount(
                        features[i, valid[i]], minlength=f
                    )

            def capture_hook(module, args):
                activation = args[0].detach().requires_grad_(True)
                capture["activation"] = activation
                return (activation,)

            handle = projection.register_forward_pre_hook(capture_hook)

            try:
                with torch.enable_grad():

                    logits = model(inputs)
                    activation = capture["activation"]

                    assert activation.shape[-1] == max(
                        stop for _, stop in components.values()
                    )

                    for k in range(3):

                        target = (
                            logits[:, k+1] - logits[:, 0]
                        ).sum()

                        gradient = torch.autograd.grad(
                            target, activation,
                            retain_graph=(k < 2)
                        )[0]

                        attribution = (
                            gradient * activation
                        ).detach().numpy().astype(np.float64)

                        attribution *= valid[..., None]

                        assert np.isfinite(attribution).all()

                        for j, (a, b) in enumerate(
                            components.values()
                        ):
                            block = attribution[..., a:b]

                            component_abs[seed_index, idx, k, j] = (
                                np.abs(block).sum(axis=(1, 2))
                            )
                            component_signed[seed_index, idx, k, j] = (
                                block.sum(axis=(1, 2))
                            )

                        event_abs = np.abs(attribution).sum(axis=-1)
                        event_signed = attribution.sum(axis=-1)

                        for i, position in enumerate(idx):

                            selected = valid[i]
                            feature_ids = features[i, selected]

                            feature_abs[seed_index, position, k] = (
                                np.bincount(
                                    feature_ids,
                                    weights=event_abs[i, selected],
                                    minlength=f
                                )
                            )

                            feature_signed[seed_index, position, k] = (
                                np.bincount(
                                    feature_ids,
                                    weights=event_signed[i, selected],
                                    minlength=f
                                )
                            )

            finally:
                handle.remove()
                capture.clear()

            # Component-wise frozen zeroing.

            with torch.no_grad():

                for j, (a, b) in enumerate(components.values()):

                    def zero_hook(module, args, a=a, b=b):
                        x = args[0].clone()
                        x[..., a:b] = 0
                        return (x,)

                    handle = projection.register_forward_pre_hook(
                        zero_hook
                    )

                    try:
                        perturbed_probs[seed_index, idx, j] = (
                            model(inputs).softmax(1).numpy()
                        )
                    finally:
                        handle.remove()

            processed[idx] = True

            if batch_number % 20 == 0:
                print(
                    name, SEEDS[seed_index],
                    f"| {processed.sum()}/{n}",
                    f"| {(time.time()-start)/60:.1f} min",
                    flush=True
                )

        assert processed.all()

        del model, checkpoint, activation, gradient, logits
        gc.collect()

    assert np.isfinite(baseline_probs).all()
    assert np.isfinite(perturbed_probs).all()

    assert np.allclose(
        component_abs.sum(-1), feature_abs.sum(-1),
        atol=1e-6, rtol=1e-6
    )

    assert np.allclose(
        component_signed.sum(-1), feature_signed.sum(-1),
        atol=1e-6, rtol=1e-6
    )

    ensemble = baseline_probs.mean(axis=0)
    baseline_ap = macro_ap(labels, ensemble)

    assert abs(baseline_ap - expected_ap) <= 1e-4

    # Aggregate component attribution.

    component_rows = []

    for k, outcome in enumerate(CLASS_NAMES[1:]):

        magnitudes = component_abs[:, :, k].mean(axis=(0, 1))

        for j, (component, (a, b)) in enumerate(components.items()):

            component_rows.append({
                "outcome": outcome,
                "component": component,
                "dimensions": b-a,
                "mean_absolute_attribution": float(magnitudes[j]),
                "magnitude_fraction": float(
                    magnitudes[j] / max(magnitudes.sum(), 1e-12)
                ),
                "mean_absolute_per_dimension": float(
                    magnitudes[j] / (b-a)
                ),
                "mean_signed_attribution": float(
                    component_signed[:, :, k, j].mean()
                )
            })

    component_table = pd.DataFrame(component_rows)

    # Clinical feature name mapping from verified audit.

    mapping_path = (
        AUDIT / "CELL_011_loader_and_features"
        / "clinical_feature_id_mapping.csv"
    )

    mapping = pd.read_csv(mapping_path)

    id_column = next(
        x for x in ["feature_id", "id", "token_id"]
        if x in mapping.columns
    )

    name_column = next(
        x for x in ["feature_name", "feature", "token"]
        if x in mapping.columns
    )

    feature_names = dict(zip(
        mapping[id_column].astype(int),
        mapping[name_column].astype(str)
    ))

    feature_rows = []

    for k, outcome in enumerate(CLASS_NAMES[1:]):

        for feature_id in range(f):

            absolute = feature_abs[:, :, k, feature_id]
            observed = feature_counts[:, feature_id] > 0

            feature_rows.append({
                "outcome": outcome,
                "feature_id": feature_id,
                "feature_name": feature_names.get(
                    feature_id, f"feature_id_{feature_id}"
                ),
                "observation_fraction": float(observed.mean()),
                "mean_absolute_attribution": float(absolute.mean()),
                "mean_signed_attribution": float(
                    feature_signed[:, :, k, feature_id].mean()
                ),
                "mean_absolute_per_event": float(
                    absolute.sum() /
                    max(s * feature_counts[:, feature_id].sum(), 1)
                )
            })

    feature_table = pd.DataFrame(feature_rows)

    perturbation_rows = []

    for j, component in enumerate(components):

        probs = perturbed_probs[:, :, j].mean(axis=0)
        ap = macro_ap(labels, probs)

        perturbation_rows.append({
            "component": component,
            "baseline_macro_ap": baseline_ap,
            "perturbed_macro_ap": ap,
            "macro_ap_drop": baseline_ap-ap,
            **{
                f"class_{k}_ap": float(
                    average_precision_score(labels == k, probs[:, k])
                )
                for k in range(4)
            }
        })

    perturbation_table = pd.DataFrame(
        perturbation_rows
    ).sort_values("macro_ap_drop", ascending=False)

    # Cross-seed agreement.

    consistency_rows = []

    for k, outcome in enumerate(CLASS_NAMES[1:]):

        for a in range(s):
            for b in range(a+1, s):

                component_rho = spearmanr(
                    component_abs[a, :, k].mean(0),
                    component_abs[b, :, k].mean(0)
                ).statistic

                observed = feature_counts.sum(0) > 0

                feature_rho = spearmanr(
                    feature_abs[a, :, k].mean(0)[observed],
                    feature_abs[b, :, k].mean(0)[observed]
                ).statistic

                consistency_rows.append({
                    "outcome": outcome,
                    "seed_a": SEEDS[a],
                    "seed_b": SEEDS[b],
                    "component_spearman": float(component_rho),
                    "feature_spearman": float(feature_rho)
                })

    consistency_table = pd.DataFrame(consistency_rows)

    display(component_table)
    display(perturbation_table)
    display(consistency_table)

    for outcome in CLASS_NAMES[1:]:
        display(feature_table.loc[
            (feature_table["outcome"] == outcome)
            & (feature_table["feature_id"] >= 4)
            & (feature_table["observation_fraction"] >= 0.05)
        ].nlargest(10, "mean_absolute_attribution"))

    component_table.to_csv(
        output_root / "component_attribution.csv", index=False
    )
    feature_table.to_csv(
        output_root / "clinical_feature_attribution.csv", index=False
    )
    perturbation_table.to_csv(
        output_root / "component_perturbation.csv", index=False
    )
    consistency_table.to_csv(
        output_root / "cross_seed_consistency.csv", index=False
    )

    archive = output_root / "RESTRICTED_attributions.npz"
    temp = archive.with_suffix(".tmp.npz")

    np.savez_compressed(
        temp,
        stay_ids=archived_ids,
        labels=labels,
        seeds=np.asarray(SEEDS[:s]),
        component_names=np.asarray(list(components)),
        component_absolute=component_abs,
        component_signed=component_signed,
        feature_absolute=feature_abs,
        feature_signed=feature_signed,
        feature_counts=feature_counts,
        baseline_probabilities=baseline_probs,
        perturbed_probabilities=perturbed_probs
    )

    temp.replace(archive)

    summary = {
        "status": "PASS",
        "model": name,
        "validation_stays": n,
        "seeds": SEEDS[:s],
        "baseline_macro_ap": baseline_ap,
        "maximum_replay_error": float(
            np.abs(baseline_probs-archived_probs).max()
        ),
        "component_perturbation": perturbation_rows,
        "mean_component_rank_consistency": float(
            consistency_table["component_spearman"].mean()
        ),
        "mean_feature_rank_consistency": float(
            consistency_table["feature_spearman"].mean()
        ),
        "attribution_conservation_verified": True,
        "numeric_clipping_restored": True,
        "replay_maximum_tolerance": REPLAY_MAX_TOL,
        "replay_mean_tolerance": REPLAY_MEAN_TOL,
        "replay_class_ap_tolerance": REPLAY_AP_TOL,
        "replay_threshold_adjustment_post_diagnostic": True,
        "prediction_disagreements": 0,
        "archived_metrics_modified": False,
        "method": "Gradient times internal activation",
        "target": "Outcome logit minus no-event logit",
        "causal_claims": False,
        "training_executed": False,
        "test_data_used": False,
        "attribution_sha256": sha256_file(archive),
        "runtime_minutes": round((time.time()-start)/60, 3)
    }

    save_json_atomic(summary, output_root / "summary.json")

    print(json.dumps(summary, indent=2))

    return summary
