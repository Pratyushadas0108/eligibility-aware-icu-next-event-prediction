"""Recovered original MOMENT notebook functions. Reference only; requires original runtime globals and licensed upstream MOMENT package."""
import numpy as np
import torch
import torch.nn as nn
import copy

def construct_clinical_grid(
    item,
    verified_time_formula=False,
):

    assert verified_time_formula, (
        "Time normalization formula must be "
        "verified before building clinical grids."
    )

    inputs = item["inputs"]

    features = (

        inputs["feature_ids"]

        .numpy().astype(np.int64)
    )

    numeric_values = np.clip(

        inputs["numeric_values"]
        .numpy().astype(np.float32),

        -10.0,

        10.0,
    )

    present = (

        inputs["numeric_present"]

        .numpy().astype(bool)
    )

    absolute_time = (

        inputs["absolute_time"]

        .numpy().astype(np.float64)
    )

    assert np.isfinite(
        absolute_time
    ).all()

    assert (

        (absolute_time >= 0)

        & (absolute_time < 1)

    ).all()

    assert (

        np.diff(absolute_time) >= -1e-6

    ).all()

    # Valid only after verifying linear mapping
    # from 12-hour elapsed time to [0,1).

    bins = np.floor(

        absolute_time * N_BINS

    ).astype(np.int64)

    assert (
        (bins >= 0)
        & (bins < N_BINS)
    ).all()

    grid = np.zeros(

        (N_CHANNELS, N_BINS),

        dtype=np.float32,
    )

    written_measurements = 0

    for position in np.flatnonzero(present):

        feat = int(features[position])

        channel = FEATURE_LOOKUP.get(feat)

        if channel is None:

            continue

        b = int(bins[position])

        grid[channel, b] = (
            numeric_values[position]
        )

        grid[NF + channel, b] = 1.0

        written_measurements += 1

    assert np.isfinite(grid).all()

    assert np.isin(
        grid[NF:],
        [0.0, 1.0],
    ).all()

    assert np.all(

        grid[:NF][grid[NF:] == 0] == 0

    )

    return grid, written_measurements

def prepare_moment_input(grid):

    # Grid: [batch, 146, 48]

    assert grid.ndim == 3

    assert grid.shape[1] == N_CHANNELS

    assert grid.shape[2] == N_BINS

    padded = torch.zeros(

        (
            grid.shape[0],
            N_CHANNELS,
            512,
        ),

        dtype=grid.dtype,

        device=grid.device,
    )

    padded[:, :, :N_BINS] = grid

    input_mask = torch.zeros(

        (grid.shape[0], 512),

        dtype=torch.long,

        device=grid.device,
    )

    input_mask[:, :N_BINS] = 1

    return padded, input_mask

def extract_moment_representation(x):

    assert x.ndim == 3

    assert x.shape[1:] == (146, 48)

    input_mask = torch.ones(

        x.shape[0],

        48,

        dtype=torch.long,

        device=x.device,
    )

    result = moment_model(

        x_enc=x,

        input_mask=input_mask,

        reduction="concat",
    )

    assert result.embeddings.shape == (

        x.shape[0],

        6,

        EMBEDDING_DIM,
    )

    # Exact operation used by the original
    # MOMENT classification head.

    representation = result.embeddings.mean(
        dim=1
    )

    assert representation.shape == (

        x.shape[0],

        EMBEDDING_DIM,
    )

    assert torch.isfinite(
        representation
    ).all()

    return representation, result.logits

class FrozenMOMENTClassifier(nn.Module):

    def __init__(self):

        super().__init__()

        self.dropout = nn.Dropout(0.1)

        self.linear = nn.Linear(

            EMBEDDING_DIM,

            4,
        )

    def forward(self, x):

        return self.linear(

            self.dropout(x)
        )

def make_moment_model(initialization, seed):

    assert initialization in [

        "pretrained",

        "random",
    ]

    set_seed(seed)

    kwargs = {

        "task_name": "classification",

        "n_channels": 146,

        "num_class": 4,

        "freeze_encoder": False,

        "freeze_embedder": False,

        "freeze_head": False,
    }

    if initialization == "pretrained":

        model = MOMENTPipeline.from_pretrained(

            str(PUBLIC_MODEL_ROOT),

            model_kwargs=copy.deepcopy(kwargs),

            local_files_only=True,
        )

    else:

        # Construct from configuration only.
        # Do not load published checkpoint weights.

        model = MOMENTPipeline(

            config=copy.deepcopy(PUBLIC_CONFIG),

            model_kwargs=copy.deepcopy(kwargs),
        )

    model.init()

    # Ensure all model parameters are trainable.

    for parameter in model.parameters():

        parameter.requires_grad_(True)

    # Both models receive exactly the same
    # classification-head initialization for a seed.

    set_seed(seed + 100000)

    model.head.linear.reset_parameters()

    return model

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
