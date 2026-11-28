"""Source-preserved research model architecture."""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

class CorrectionEventTransformer(nn.Module):
    def __init__(self, vocabulary_sizes, config, maximum_events=512):
        super().__init__()
        self.maximum_events = maximum_events
        self.continuous_fields = list(config["continuous_fields"])
        specifications = [
            ("feature_ids", "feature_vocabulary", "feature_embedding_dimension"),
            ("event_type_ids", "event_type_vocabulary", "event_type_embedding_dimension"),
            ("source_ids", "source_vocabulary", "source_embedding_dimension"),
            ("unit_ids", "unit_vocabulary", "unit_embedding_dimension"),
            ("category_ids", "category_vocabulary", "category_embedding_dimension"),
        ]
        self.embeddings = nn.ModuleDict()
        embedded_dimension = 0
        for field, vocabulary, dimension_key in specifications:
            dimension = config[dimension_key]
            self.embeddings[field] = nn.Embedding(
                vocabulary_sizes[vocabulary], dimension, padding_idx=0
            )
            embedded_dimension += dimension

        continuous_dimension = config["continuous_projection_dimension"]
        self.continuous_projection = nn.Sequential(
            nn.Linear(len(self.continuous_fields), continuous_dimension),
            nn.GELU(),
        )
        dimension = config["model_dimension"]
        self.event_projection = nn.Linear(
            embedded_dimension + continuous_dimension, dimension
        )
        self.cls_token = nn.Parameter(torch.empty(1, 1, dimension))
        self.position_embedding = nn.Parameter(
            torch.empty(1, maximum_events + 1, dimension)
        )
        self.dropout = nn.Dropout(config["dropout"])
        layer = nn.TransformerEncoderLayer(
            d_model=dimension,
            nhead=config["number_of_heads"],
            dim_feedforward=config["feedforward_dimension"],
            dropout=config["dropout"],
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=config["number_of_layers"],
            enable_nested_tensor=False,
        )
        # Initialize cloned layer matrices independently.
        for encoder_layer in self.encoder.layers:
            for parameter in encoder_layer.parameters():
                if parameter.ndim > 1:
                    nn.init.xavier_uniform_(parameter)

        self.output_norm = nn.LayerNorm(dimension)
        self.classifier = nn.Linear(dimension, config["output_classes"])
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.position_embedding, std=0.02)

    def forward(self, inputs):
        allowed = (
            set(self.embeddings.keys())
            | set(self.continuous_fields)
            | {"valid_event_mask"}
        )
        assert set(inputs) == allowed, "Unexpected/missing model input fields."
        valid = inputs["valid_event_mask"]
        assert valid.dtype == torch.bool
        batch, length = valid.shape
        assert 1 <= length <= self.maximum_events
        assert valid.any(dim=1).all()

        embedded = [
            embedding(inputs[field])
            for field, embedding in self.embeddings.items()
        ]
        continuous = torch.stack([
            inputs[field].float().clamp(-10, 10)
            if field == "numeric_values" else inputs[field].float()
            for field in self.continuous_fields
        ], dim=-1)
        embedded.append(self.continuous_projection(continuous))
        event = self.event_projection(torch.cat(embedded, dim=-1))

        sequence = torch.cat([
            self.cls_token.expand(batch, -1, -1), event
        ], dim=1)
        sequence = self.dropout(
            sequence + self.position_embedding[:, :length + 1]
        )
        valid_with_cls = torch.cat([
            torch.ones((batch, 1), dtype=torch.bool, device=valid.device),
            valid,
        ], dim=1)
        encoded = self.encoder(
            sequence, src_key_padding_mask=~valid_with_cls
        )
        # Four unrestricted output logits; no candidate mask.
        return self.classifier(self.output_norm(encoded[:, 0]))
