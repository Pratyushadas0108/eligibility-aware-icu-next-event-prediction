
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

class CorrectionEventLSTM(nn.Module):
    def __init__(self, vocabulary_sizes, config, maximum_events=512):
        super().__init__()
        self.maximum_events = maximum_events
        self.continuous_fields = list(config["continuous_fields"])

        specifications = [
            ("feature_ids", "feature_vocabulary",
             "feature_embedding_dimension"),
            ("event_type_ids", "event_type_vocabulary",
             "event_type_embedding_dimension"),
            ("source_ids", "source_vocabulary",
             "source_embedding_dimension"),
            ("unit_ids", "unit_vocabulary",
             "unit_embedding_dimension"),
            ("category_ids", "category_vocabulary",
             "category_embedding_dimension"),
        ]

        self.embeddings = nn.ModuleDict()
        embedded_dimension = 0

        for field, vocabulary, dimension_key in specifications:
            dimension = int(config[dimension_key])
            self.embeddings[field] = nn.Embedding(
                vocabulary_sizes[vocabulary],
                dimension,
                padding_idx=0,
            )
            embedded_dimension += dimension

        continuous_dimension = int(
            config["continuous_projection_dimension"]
        )

        self.continuous_projection = nn.Sequential(
            nn.Linear(
                len(self.continuous_fields),
                continuous_dimension,
            ),
            nn.GELU(),
        )

        projection_dimension = int(
            config["event_projection_dimension"]
        )

        self.event_projection = nn.Linear(
            embedded_dimension + continuous_dimension,
            projection_dimension,
        )

        self.input_dropout = nn.Dropout(
            config["input_dropout"]
        )

        self.lstm = nn.LSTM(
            input_size=projection_dimension,
            hidden_size=config["lstm_hidden_dimension"],
            num_layers=config["lstm_layers"],
            dropout=config["recurrent_dropout"],
            bidirectional=False,
            batch_first=True,
        )

        self.output_norm = nn.LayerNorm(
            config["lstm_hidden_dimension"]
        )

        self.classifier = nn.Linear(
            config["lstm_hidden_dimension"], 4
        )

    def forward(self, inputs):
        expected = (
            set(self.embeddings)
            | set(self.continuous_fields)
            | {"valid_event_mask"}
        )

        assert set(inputs) == expected

        valid = inputs["valid_event_mask"]
        assert valid.dtype == torch.bool

        batch_size, padded_length = valid.shape
        assert 1 <= padded_length <= self.maximum_events

        lengths = valid.sum(dim=1)
        assert torch.all(lengths > 0)

        expected_mask = (
            torch.arange(
                padded_length, device=valid.device
            )[None, :] < lengths[:, None]
        )
        assert torch.equal(valid, expected_mask)

        embedded = [
            layer(inputs[field])
            for field, layer in self.embeddings.items()
        ]

        continuous = torch.stack([
            inputs[field].float().clamp(-10, 10)
            if field == "numeric_values"
            else inputs[field].float()
            for field in self.continuous_fields
        ], dim=-1)

        embedded.append(
            self.continuous_projection(continuous)
        )

        events = self.event_projection(
            torch.cat(embedded, dim=-1)
        )

        events = self.input_dropout(events)

        packed = pack_padded_sequence(
            events,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )

        _, (hidden, _) = self.lstm(packed)

        # Final valid top-layer hidden state, in original batch order.
        return self.classifier(
            self.output_norm(hidden[-1])
        )
