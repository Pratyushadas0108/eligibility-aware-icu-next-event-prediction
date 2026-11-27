import numpy as np

def build_corrected_transitions(
    history_state,
    adjudicated_eligibility,
    outcome_labels,
    outcome_observed,
    event_time_hours,
    horizon_hours=24.0,
    tie_atol_hours=1e-6,
):
    """
    All inputs have shape (N, 3), ordered AKI / ventilation / vasopressor.

    history_state:
        -1 = unknown from available information
         0 = explicitly adjudicated absent from available information
         1 = presence established from available information
        Do not encode lack of documentation as confirmed absence.

    adjudicated_eligibility:
        -1 = unresolved, 0 = ineligible, 1 = eligible.
        Used for target adjudication only; never returned as a model feature.

    outcome_labels / outcome_observed:
        -1 = unknown, 0 = negative/unobserved, 1 = positive/observed.
        Eligible outcomes must have observed=1 and label in {0,1}.

    Positive event times must lie strictly inside (0, horizon_hours).
    Time zero is excluded by the executable strict-future contract.
    """
    h = np.asarray(history_state)
    e = np.asarray(adjudicated_eligibility)
    y = np.asarray(outcome_labels)
    o = np.asarray(outcome_observed)
    t = np.asarray(event_time_hours, dtype=np.float64)

    assert h.ndim == 2 and h.shape[1] == 3
    assert all(a.shape == h.shape for a in (e, y, o, t))
    assert all(np.isin(a, [-1, 0, 1]).all() for a in (h, e, y, o))
    assert np.isfinite(horizon_hours) and horizon_hours > 0
    assert np.isfinite(tie_atol_hours) and tie_atol_hours >= 0

    n = len(h)

    # Observable inputs only: preserve unknown status explicitly.
    history_present = (h == 1).astype(np.float32)
    history_known = (h != -1).astype(np.float32)

    # Unknown history does not justify hard exclusion.
    prediction_mask = np.ones((n, 4), dtype=bool)
    prediction_mask[:, 1:] = h != 1

    labels = np.full(n, -1, dtype=np.int64)
    valid = np.zeros(n, dtype=bool)
    reasons = np.full(n, "UNPROCESSED", dtype="<U48")
    event_times = np.full(n, np.nan, dtype=np.float64)
    ties = np.zeros(n, dtype=np.int16)

    for i in range(n):
        if (e[i] == -1).any():
            reasons[i] = "UNRESOLVED_TARGET_ELIGIBILITY"
            continue

        candidates = e[i] == 1

        # Exclude, rather than manufacture an easy no-event example.
        if not candidates.any():
            reasons[i] = "NO_ELIGIBLE_CLINICAL_CANDIDATE"
            continue

        # A documented prior condition cannot also be eligible as incident.
        if ((h[i] == 1) & candidates).any():
            reasons[i] = "HISTORY_ELIGIBILITY_CONFLICT"
            continue

        if not (o[i, candidates] == 1).all():
            reasons[i] = "INCOMPLETE_OUTCOME_OBSERVATION"
            continue

        if not np.isin(y[i, candidates], [0, 1]).all():
            reasons[i] = "UNKNOWN_ELIGIBLE_OUTCOME_LABEL"
            continue

        positives = np.flatnonzero(candidates & (y[i] == 1))

        if len(positives) == 0:
            labels[i] = 0
            valid[i] = True
            reasons[i] = "VALID_NO_EVENT"
            continue

        positive_times = t[i, positives]
        if not np.isfinite(positive_times).all():
            reasons[i] = "NONFINITE_POSITIVE_EVENT_TIME"
            continue

        if ((positive_times <= 0) |
            (positive_times >= horizon_hours)).any():
            reasons[i] = "POSITIVE_EVENT_OUTSIDE_HORIZON"
            continue

        earliest = positive_times.min()
        tied = np.isclose(
            positive_times, earliest,
            atol=tie_atol_hours, rtol=0,
        )
        ties[i] = int(tied.sum())

        if ties[i] != 1:
            reasons[i] = "EARLIEST_EVENT_TIE"
            continue

        winner = int(positives[np.argmin(positive_times)]) + 1
        assert prediction_mask[i, winner]
        labels[i] = winner
        event_times[i] = earliest
        valid[i] = True
        reasons[i] = "VALID_EVENT"

    return {
        "history_present": history_present,
        "history_known": history_known,
        "prediction_candidate_mask": prediction_mask,
        "next_event_label": labels,
        "next_event_valid_mask": valid,
        "time_to_next_event": event_times,
        "tie_count": ties,
        "adjudication_reason": reasons,
    }


def adjudicate_incident_targets(
    adjudicated_eligibility, outcome_labels,
    outcome_observed, event_time_hours
):
    eligibility = np.asarray(adjudicated_eligibility)
    # Predictor history is deliberately not an input to target adjudication.
    unknown_predictor_history = np.full(eligibility.shape, -1, dtype=np.int8)
    result = build_corrected_transitions(
        unknown_predictor_history,
        eligibility, outcome_labels, outcome_observed, event_time_hours
    )
    # Export targets only; never export retrospective eligibility as a mask.
    return {
        key: result[key] for key in [
            "next_event_label", "next_event_valid_mask",
            "time_to_next_event", "tie_count", "adjudication_reason"
        ]
    }
