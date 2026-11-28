"""Reusable clinical inference functions.
Requires frozen vocabulary, normalization statistics,
field definitions and verified model artifacts.
Research use only.
"""

import json
import numpy as np
import pandas as pd
import torch

if not __debug__:
    raise RuntimeError("Clinical input validation requires Python assertions enabled")

ID_FIELDS = {
    "feature_ids": "feature_vocabulary",
    "event_type_ids": "event_type_vocabulary",
    "source_ids": "source_vocabulary",
    "unit_ids": "unit_vocabulary",
    "category_ids": "category_vocabulary"
}
CONTINUOUS_FIELDS = [
    "numeric_values",
    "numeric_present",
    "categorical_present",
    "absolute_time",
    "same_feature_gap",
    "any_event_gap",
    "same_gap_present",
    "any_gap_present",
    "clipped_to_icu_start"
]
MODEL_FIELDS = list(ID_FIELDS) + CONTINUOUS_FIELDS

def make_feature(name, unit, kind):

    return json.dumps(
        [str(name), str(unit), str(kind)],
        ensure_ascii=False,
        separators=(",", ":")
    )

def make_category(feature, value):

    return json.dumps(
        [str(feature), str(value)],
        ensure_ascii=False,
        separators=(",", ":")
    )

def encode_gap(values):

    values = np.asarray(values, dtype=float)

    present = np.isfinite(values)

    assert (values[present] >= 0).all()

    encoded = np.zeros(len(values), dtype=np.float32)

    encoded[present] = (
        np.log1p(
            np.clip(values[present], 0, 12)
        ) / np.log1p(12)
    ).astype(np.float32)

    return encoded, present.astype(np.uint8)

def encode_clinical_events(events, strict=True, *, VOCAB, STATS):

    """
    Encode one ICU stay using frozen TRAIN preprocessing.

    Observation window: [0,12)
    Availability must be established before the landmark.
    No patient identifiers or outcome labels enter tensors.
    """

    if isinstance(events, pd.DataFrame):
        frame = events.copy().reset_index(drop=True)
    else:
        frame = pd.DataFrame(events)

    if len(frame) == 0:

        inputs = {}

        for field, vocabulary in ID_FIELDS.items():

            inputs[field] = torch.tensor(
                [[VOCAB[vocabulary]["NO_EVENT"]]],
                dtype=torch.long
            )

        for field in CONTINUOUS_FIELDS:

            inputs[field] = torch.zeros(
                (1, 1), dtype=torch.float32
            )

        inputs["valid_event_mask"] = torch.ones(
            (1, 1), dtype=torch.bool
        )

        return inputs, {
            "original_events": 0,
            "retained_events": 1,
            "no_event_token_used": True
        }, pd.DataFrame()

    required = {
        "time_hours",
        "availability_hours",
        "feature_name",
        "unit",
        "event_type",
        "source_family",
        "source_event_id"
    }

    assert required.issubset(frame.columns), (
        required - set(frame.columns)
    )

    if "numeric_value" not in frame:
        frame["numeric_value"] = np.nan

    if "categorical_value" not in frame:
        frame["categorical_value"] = None

    frame["time_hours"] = pd.to_numeric(
        frame["time_hours"], errors="raise"
    )

    frame["availability_hours"] = pd.to_numeric(
        frame["availability_hours"], errors="raise"
    )

    assert np.isfinite(frame["time_hours"]).all()

    assert np.isfinite(frame["availability_hours"]).all()

    assert frame["time_hours"].between(
        0, 12, inclusive="left"
    ).all(), "Observation time outside study window."

    assert frame["availability_hours"].between(
        0, 12, inclusive="left"
    ).all(), "Observation not available before landmark."

    assert (
        frame["availability_hours"] >= frame["time_hours"]
    ).all()

    frame["source_event_id"] = (
        frame["source_event_id"].astype(str)
    )

    assert frame["source_event_id"].is_unique

    assert frame["event_type"].isin([
        "NUMERIC_RECORD",
        "CATEGORICAL_RECORD"
    ]).all()

    frame["feature_token"] = [
        make_feature(name, unit, kind)
        for name, unit, kind in frame[
            ["feature_name", "unit", "event_type"]
        ].itertuples(index=False, name=None)
    ]

    frame["feature_ids"] = (
        frame["feature_token"]
        .map(VOCAB["feature_vocabulary"])
        .fillna(VOCAB["feature_vocabulary"]["UNK"])
        .astype(np.int32)
    )

    mapping_columns = {
        "event_type_ids": (
            "event_type", "event_type_vocabulary"
        ),
        "source_ids": (
            "source_family", "source_vocabulary"
        ),
        "unit_ids": (
            "unit", "unit_vocabulary"
        )
    }

    for field, (column, vocabulary) in mapping_columns.items():

        frame[field] = (
            frame[column]
            .map(VOCAB[vocabulary])
            .fillna(VOCAB[vocabulary]["UNK"])
            .astype(np.int32)
        )

    unknown_features = int(
        (frame["feature_ids"] ==
         VOCAB["feature_vocabulary"]["UNK"]).sum()
    )

    if strict:

        assert unknown_features == 0, (
            "Unsupported feature/unit/event-type combination."
        )

        for field in [
            "event_type_ids", "source_ids", "unit_ids"
        ]:

            assert not (
                frame[field] == VOCAB[ID_FIELDS[field]]["UNK"]
            ).any(), f"Unsupported mapping: {field}"

    raw = pd.to_numeric(
        frame["numeric_value"],
        errors="raise"
    ).to_numpy(float)

    tokens = frame["feature_token"]

    lower = tokens.map(STATS["percentile_01"]).to_numpy(float)
    upper = tokens.map(STATS["percentile_99"]).to_numpy(float)
    center = tokens.map(STATS["median"]).to_numpy(float)
    scale = tokens.map(STATS["normalization_scale"]).to_numpy(float)

    usable = (
        np.isfinite(raw)
        & np.isfinite(lower)
        & np.isfinite(upper)
        & np.isfinite(center)
        & np.isfinite(scale)
        & (scale > 0)
    )

    if strict:

        assert not (
            np.isfinite(raw) & ~usable
        ).any(), "Numeric input lacks frozen normalization."

    normalized = np.zeros(len(frame), dtype=np.float32)

    normalized[usable] = (
        (
            np.clip(
                raw[usable],
                lower[usable],
                upper[usable]
            ) - center[usable]
        ) / scale[usable]
    ).astype(np.float32)

    assert np.isfinite(normalized).all()

    frame["numeric_values"] = normalized
    frame["numeric_present"] = usable.astype(np.uint8)

    category_present = frame["categorical_value"].notna()

    frame["categorical_present"] = category_present.astype(
        np.uint8
    )

    frame["category_ids"] = VOCAB[
        "category_vocabulary"
    ]["MISSING"]

    for i in frame.index[category_present]:

        token = make_category(
            frame.at[i, "feature_token"],
            frame.at[i, "categorical_value"]
        )

        frame.at[i, "category_ids"] = VOCAB[
            "category_vocabulary"
        ].get(
            token,
            VOCAB["category_vocabulary"]["UNK"]
        )

    frame["absolute_time"] = (
        frame["time_hours"] / 12
    ).clip(0, 1).astype(np.float32)

    frame = frame.sort_values(
        [
            "time_hours",
            "availability_hours",
            "feature_token",
            "source_event_id"
        ],
        kind="stable"
    ).reset_index(drop=True)

    # Compute gaps on the complete event stream.

    same_hours = frame.groupby(
        "feature_token", sort=False
    )["time_hours"].diff().to_numpy()

    any_hours = frame["time_hours"].diff().to_numpy()

    (
        frame["same_feature_gap"],
        frame["same_gap_present"]
    ) = encode_gap(same_hours)

    (
        frame["any_event_gap"],
        frame["any_gap_present"]
    ) = encode_gap(any_hours)

    frame["clipped_to_icu_start"] = np.uint8(0)

    original_count = len(frame)

    # Truncation happens only after gap computation.

    retained = frame.tail(512).copy().reset_index(drop=True)

    inputs = {}

    for field in ID_FIELDS:

        inputs[field] = torch.tensor(
            retained[field].to_numpy(np.int64),
            dtype=torch.long
        ).unsqueeze(0)

    for field in CONTINUOUS_FIELDS:

        inputs[field] = torch.tensor(
            retained[field].to_numpy(np.float32),
            dtype=torch.float32
        ).unsqueeze(0)

    inputs["valid_event_mask"] = torch.ones(
        (1, len(retained)), dtype=torch.bool
    )

    for field in MODEL_FIELDS:

        assert inputs[field].shape == (1, len(retained))

        assert torch.isfinite(inputs[field]).all()

    audit = {
        "original_events": original_count,
        "retained_events": len(retained),
        "truncated_events": original_count - len(retained),
        "unknown_features": unknown_features,
        "numeric_events": int(retained["numeric_present"].sum()),
        "categorical_events": int(
            retained["categorical_present"].sum()
        ),
        "no_event_token_used": False,
        "gaps_computed_before_truncation": True
    }

    return inputs, audit, retained

def construct_pooled_features(inputs):

    def as_array(name):

        value = inputs[name]

        if isinstance(value, torch.Tensor):

            value = value.detach().cpu().numpy()

        array = np.asarray(value)
        if array.ndim not in (1, 2) or (array.ndim == 2 and array.shape[0] != 1):
            raise ValueError("Only one clinical record per pooling call is supported")
        return array.reshape(-1)

    f = as_array("feature_ids").astype(int)

    c = as_array("category_ids").astype(int)

    v = np.clip(
        as_array("numeric_values").astype(np.float64),
        -10.0, 10.0
    )

    nm = as_array("numeric_present").astype(bool)

    cm = as_array("categorical_present").astype(bool)

    if "valid_event_mask" in inputs:

        valid = as_array(
            "valid_event_mask"
        ).astype(bool)

        f, c, v, nm, cm = [
            array[valid]
            for array in [f, c, v, nm, cm]
        ]

    length = len(f)

    assert length > 0

    assert ((f >= 0) & (f < 103)).all()
    assert ((c >= 0) & (c < 105)).all()

    counts = np.bincount(
        f[nm], minlength=103
    )

    sums = np.bincount(
        f[nm],
        weights=v[nm],
        minlength=103
    )

    means = np.divide(
        sums,
        counts,
        out=np.zeros(103),
        where=counts > 0
    )

    last_values = np.zeros(103)

    for fid, value in zip(f[nm], v[nm]):

        last_values[fid] = value

    feature_fraction = (
        np.bincount(f, minlength=103)
        / length
    )

    category_fraction = (
        np.bincount(c[cm], minlength=105)
        / length
    )

    vector = np.concatenate([
        means,
        last_values,
        feature_fraction,
        category_fraction
    ])

    assert vector.shape == (414,)
    assert np.isfinite(vector).all()

    return vector