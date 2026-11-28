import math
import torch
from torch import nn
from .original_transformer import CorrectionEventTransformer

class V4TemporalTransformer(nn.Module):

    def __init__(
        self,
        vocabulary_sizes,
        config,
        maximum_events,
        relative_time=False,
        pooling="cls"
    ):
        super().__init__()

        self.base = CorrectionEventTransformer(
            vocabulary_sizes,
            config,
            maximum_events
        )

        self.relative_time = relative_time
        self.pooling = pooling
        self.d_model = config["model_dimension"]

        # Locate the verified original Transformer encoder.

        encoders = [
            name for name, module in self.base.named_modules()
            if isinstance(module, nn.TransformerEncoder)
        ]

        assert len(encoders) == 1, encoders

        self.encoder_path = encoders[0]

        encoder = self.base.get_submodule(
            self.encoder_path
        )

        assert encoder.layers[0].self_attn.batch_first

        if relative_time:

            self.relative_time_projection = nn.Sequential(
                nn.Linear(6, 32),
                nn.GELU(),
                nn.Linear(32, self.d_model)
            )

        assert pooling in ["cls", "mean", "recency"]

    def forward(self, inputs):

        valid = inputs["valid_event_mask"].bool()

        assert valid.ndim == 2
        assert valid.any(dim=1).all()

        absolute = inputs["absolute_time"].float()

        # Compute time relative to the latest retained event.
        # No future measurements or outcome history are used.

        earliest = absolute.masked_fill(
            ~valid, float("inf")
        ).amin(dim=1, keepdim=True)

        latest = absolute.masked_fill(
            ~valid, float("-inf")
        ).amax(dim=1, keepdim=True)

        duration = (latest-earliest).clamp_min(1e-6)

        relative_age = (
            (latest-absolute) / duration
        ).clamp(0, 1)

        relative_age = relative_age.masked_fill(~valid, 0)

        relative_position = (
            (absolute-earliest) / duration
        ).clamp(0, 1)

        relative_position = relative_position.masked_fill(
            ~valid, 0
        )

        encoder = self.base.get_submodule(
            self.encoder_path
        )

        handles = []

        # Relative-time encoding is added on top of the
        # existing event representations before attention.

        if self.relative_time:

            def temporal_hook(module, args, kwargs):

                if len(args):
                    hidden = args[0]
                else:
                    hidden = kwargs["src"]

                assert hidden.shape[:2] == (
                    valid.shape[0], valid.shape[1]+1
                )

                features = torch.stack([
                    relative_position,
                    relative_age,
                    torch.sin(math.pi*relative_age),
                    torch.cos(math.pi*relative_age),
                    torch.log1p(9*relative_age),
                    torch.exp(-3*relative_age)
                ], dim=-1)

                temporal = self.relative_time_projection(
                    features
                )

                temporal = temporal * valid.unsqueeze(-1)

                cls_zero = torch.zeros(
                    temporal.shape[0], 1, temporal.shape[2],
                    device=temporal.device,
                    dtype=temporal.dtype
                )

                addition = torch.cat(
                    [cls_zero, temporal], dim=1
                )

                modified = hidden + addition.to(hidden.dtype)

                if len(args):
                    return (modified, *args[1:]), kwargs

                kwargs = dict(kwargs)
                kwargs["src"] = modified

                return args, kwargs

            handles.append(
                encoder.register_forward_pre_hook(
                    temporal_hook,
                    with_kwargs=True
                )
            )

        # Replace the CLS representation with a blend of
        # CLS and pooled valid event representations.

        if self.pooling != "cls":

            def pooling_hook(module, args, output):

                assert output.shape[:2] == (
                    valid.shape[0], valid.shape[1]+1
                )

                cls = output[:, 0, :]
                events = output[:, 1:, :]

                if self.pooling == "mean":

                    weights = valid.float()

                else:

                    weights = (
                        torch.exp(-3*relative_age)
                        * valid.float()
                    )

                weights = (
                    weights /
                    weights.sum(
                        dim=1, keepdim=True
                    ).clamp_min(1e-8)
                )

                pooled = (
                    events.float()
                    * weights.unsqueeze(-1)
                ).sum(dim=1)

                combined = (
                    0.5*cls.float() + 0.5*pooled
                ).to(output.dtype)

                return torch.cat([
                    combined.unsqueeze(1),
                    events
                ], dim=1)

            handles.append(
                encoder.register_forward_hook(
                    pooling_hook
                )
            )

        try:
            logits = self.base(inputs)
        finally:
            for handle in handles:
                handle.remove()

        return logits