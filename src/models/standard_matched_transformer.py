import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class SinusoidalPositionEncoding(nn.Module):

    def __init__(
        self,
        model_dim,
        maximum_length,
    ):

        super().__init__()

        assert model_dim % 2 == 0

        positions = torch.arange(
            maximum_length,
            dtype=torch.float32
        ).unsqueeze(1)

        frequencies = torch.exp(
            torch.arange(
                0,
                model_dim,
                2,
                dtype=torch.float32
            )
            * (
                -math.log(10000.0)
                / model_dim
            )
        )

        encoding = torch.zeros(
            maximum_length,
            model_dim,
            dtype=torch.float32
        )

        encoding[:, 0::2] = torch.sin(
            positions * frequencies
        )

        encoding[:, 1::2] = torch.cos(
            positions * frequencies
        )

        self.register_buffer(
            "encoding",
            encoding.unsqueeze(0),
            persistent=True
        )

    def forward(self, x):

        assert x.shape[1] <= (
            self.encoding.shape[1]
        )

        return x + self.encoding[
            :, :x.shape[1], :
        ].to(dtype=x.dtype)

class StandardMatchedTransformer(nn.Module):

    def __init__(
        self,
        vocabulary_sizes,
        continuous_fields,
        model_dim=128,
        heads=4,
        layers=2,
        feedforward_dim=256,
        dropout=0.25,
        maximum_events=512,
        output_classes=4,
    ):

        super().__init__()

        self.categorical_sizes = {
            "feature_ids":
                vocabulary_sizes[
                    "feature_vocabulary"
                ],

            "event_type_ids":
                vocabulary_sizes[
                    "event_type_vocabulary"
                ],

            "source_ids":
                vocabulary_sizes[
                    "source_vocabulary"
                ],

            "unit_ids":
                vocabulary_sizes[
                    "unit_vocabulary"
                ],

            "category_ids":
                vocabulary_sizes[
                    "category_vocabulary"
                ],
        }

        self.continuous_fields = list(
            continuous_fields
        )

        self.maximum_events = maximum_events
        self.model_dim = model_dim

        self.input_dim = (
            sum(self.categorical_sizes.values())
            + len(self.continuous_fields)
        )

        self.input_projection = nn.Linear(
            self.input_dim,
            model_dim
        )

        self.cls_token = nn.Parameter(
            torch.zeros(
                1, 1, model_dim
            )
        )

        nn.init.normal_(
            self.cls_token,
            mean=0.0,
            std=0.02
        )

        self.position_encoding = (
            SinusoidalPositionEncoding(
                model_dim,
                maximum_events + 1
            )
        )

        layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=layers,
            enable_nested_tensor=False
        )

        self.output_norm = nn.LayerNorm(
            model_dim
        )

        self.classifier = nn.Linear(
            model_dim,
            output_classes
        )

    def forward(self, inputs):

        valid = inputs[
            "valid_event_mask"
        ].bool()

        batch_size, sequence_length = (
            valid.shape
        )

        assert sequence_length <= (
            self.maximum_events
        )

        categorical_parts = []

        for name, classes in (
            self.categorical_sizes.items()
        ):

            categorical_parts.append(
                F.one_hot(
                    inputs[name].long(),
                    num_classes=classes
                ).float()
            )

        continuous = torch.stack(
            [
                inputs[name].float()
                for name in self.continuous_fields
            ],
            dim=-1
        )

        x = torch.cat(
            categorical_parts + [continuous],
            dim=-1
        )

        assert x.shape[-1] == self.input_dim

        x = self.input_projection(x)

        cls = self.cls_token.expand(
            batch_size,
            -1,
            -1
        )

        x = torch.cat(
            [cls, x],
            dim=1
        )

        x = self.position_encoding(x)

        cls_valid = torch.ones(
            batch_size,
            1,
            dtype=torch.bool,
            device=valid.device
        )

        full_valid = torch.cat(
            [cls_valid, valid],
            dim=1
        )

        padding_mask = ~full_valid

        encoded = self.encoder(
            x,
            src_key_padding_mask=padding_mask
        )

        pooled = self.output_norm(
            encoded[:, 0, :]
        )

        return self.classifier(pooled)
