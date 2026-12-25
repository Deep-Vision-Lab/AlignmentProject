"""Shared visual encoder: windows -> shallow CNN -> reconciled columns -> local Transformer."""
from __future__ import annotations

import torch
from torch import nn

from spatial_bpe.geometry import feature_geometry, reconciliation_weights


class SpatialCNN(nn.Module):
    """[N,1,H,w] -> [N,C,H',w']. No pooling, normalization layer or projection."""

    def __init__(self, channels, kernel, strides, activation='gelu'):
        super().__init__()
        layers, inputs = [], 1
        for stride in strides:
            layers += [nn.Conv2d(inputs, channels, kernel, stride, kernel // 2),
                       nn.GELU() if activation == 'gelu' else nn.ReLU()]
            inputs = channels
        self.layers = nn.Sequential(*layers)

    def forward(self, windows):
        return self.layers(windows)


def extract_windows(images, width, stride):
    """[B,1,H,W] -> [B,N,1,H,width], physical left-to-right."""
    return images.unfold(-1, width, stride).permute(0, 3, 1, 2, 4)


class Reconciler(nn.Module):
    """Average all observations of one global position: [B,N,C,H',w'] -> [B,C,H',T]."""

    def __init__(self, geometry, mode):
        super().__init__()
        self.length = geometry.length
        self.register_buffer('index', geometry.index.flatten(), persistent=False)
        self.register_buffer('weight', reconciliation_weights(geometry, mode), persistent=False)

    def forward(self, features):
        b, n, c, h, w = features.shape
        weighted = features * self.weight.to(features.dtype)[None, :, None, None, :]
        flat = weighted.permute(0, 2, 3, 1, 4).reshape(b, c, h, n * w)
        return flat.new_zeros(b, c, h, self.length).index_add_(-1, self.index, flat)


def columns(spatial):
    """[B,C,H',T] -> [B,T,C*H'], a pure rearrangement."""
    return spatial.flatten(1, 2).transpose(1, 2)


def restore_spatial(sequence, channels):
    """Exact inverse of `columns`."""
    b, t, d = sequence.shape
    return sequence.transpose(1, 2).reshape(b, channels, d // channels, t)


class SpatialEncoder(nn.Module):
    """Image line -> contextual feature positions in reading order, plus the final projection.

    `forward` returns positions at full feature width. The projection to the alignment
    space belongs to whole segments; see `segments.py`.
    """

    def __init__(self, config):
        super().__init__()
        from transformer_encoder import TransformerEncoder
        self.config, self.geometry = config, feature_geometry(config)
        dim = self.geometry.feature_dim
        self.cnn = SpatialCNN(config.cnn_channels, config.cnn_kernel, config.cnn_strides,
                              config.cnn_activation)
        self.reconcile = Reconciler(self.geometry, config.reconcile)
        self.transformer = TransformerEncoder(
            'tiny', dim, dropout=config.transformer_dropout, layers=config.transformer_layers,
            heads=config.transformer_heads, attention_mode='local',
            attention_radius=config.attention_radius, positional_encoding='relative_bias',
            relative_bias_max_distance=config.attention_radius,
            feedforward_dim=config.feedforward_dim)
        self.projection = nn.Linear(dim, config.embedding_dim)

    def physical_positions(self, device=None):
        """Physical position of each sequence index; decreasing when reading right to left."""
        index = torch.arange(self.geometry.length, device=device)
        return index.flip(0) if self.config.rtl else index

    def to_reading_order(self, values, dim=1):
        """Reorder per-position data from physical left-to-right into sequence order."""
        return values.flip(dim) if self.config.rtl else values

    def _window_context(self, spatial, return_stages):
        # Pool clean, reconciled CNN columns, preserving the channel x height axes.
        # Physical windows -> reading order. E5: [B,63,512].
        g = self.geometry
        local = columns(spatial)
        physical = local.unfold(1, g.per_window, self.config.window_stride // g.stride).mean(-1)
        windows = self.to_reading_order(physical)
        valid = torch.ones(windows.shape[:2], dtype=torch.bool, device=windows.device)
        result = self.transformer(windows, valid, return_layer_features=return_stages)
        context, layers = (result[0], result[2]) if return_stages else (result, ())

        def restore(values):
            # Replace each window mean by its contextual counterpart, retaining
            # fine deviations. Average overlapping updates on the original grid.
            delta = self.to_reading_order(values) - physical
            delta = delta.unflatten(-1, (g.channels, g.height)).unsqueeze(-1)
            update = self.reconcile(delta.expand(-1, -1, -1, -1, g.per_window))
            return self.to_reading_order(local + columns(update))

        output = restore(context)
        if not return_stages:
            return output, {}
        return output, dict(cnn_window_vectors=windows, transformer_input=windows,
                            window_context=context, cnn_columns=self.to_reading_order(local),
                            transformer_layers=tuple(restore(layer) for layer in layers))

    def forward(self, images, return_stages=False):
        c, g = self.config, self.geometry
        expected = (1, c.image_height, c.image_width)
        if images.ndim != 4 or tuple(images.shape[1:]) != expected:
            raise ValueError(f'Expected [B,{expected[0]},{expected[1]},{expected[2]}], got {tuple(images.shape)}')
        windows = extract_windows(images, c.window_width, c.window_stride)
        features = self.cnn(windows.flatten(0, 1)).unflatten(0, windows.shape[:2])
        spatial = self.reconcile(features)
        if c.window_tokens:
            contextual, extra = self._window_context(spatial, return_stages)
            if not return_stages:
                return contextual
            return contextual, dict(windows=windows, cnn=features, spatial=spatial, **extra,
                                    contextual=contextual,
                                    contextual_spatial=restore_spatial(self.to_reading_order(contextual), g.channels))
        tokens = self.to_reading_order(columns(spatial))
        valid = torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)  # fixed-size input
        if not return_stages:
            return self.transformer(tokens, valid)
        contextual, _, layers = self.transformer(tokens, valid, return_layer_features=True)
        return contextual, dict(windows=windows, cnn=features, spatial=spatial, transformer_input=tokens,
                                transformer_layers=layers, contextual=contextual,
                                contextual_spatial=restore_spatial(self.to_reading_order(contextual), g.channels))


def parameter_counts(model):
    groups = dict(cnn=model.cnn, transformer=model.transformer, projection=model.projection)
    counts = {name: sum(p.numel() for p in module.parameters()) for name, module in groups.items()}
    return dict(counts, total=sum(p.numel() for p in model.parameters()), text=0)
