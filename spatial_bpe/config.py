"""Configuration for the spatial BPE architecture. All shapes are derived, never hard-coded."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class SpatialBPEConfig:
    # Input
    image_height: int = 128
    image_width: int = 1024
    window_width: int = 32
    window_stride: int = 16
    resample: str = 'lanczos'  # PIL widens every filter when shrinking, so all choices antialias
    crop: str = 'auto'
    rtl: bool = True
    # Shallow CNN; one stride per layer
    cnn_channels: int = 8
    cnn_kernel: int = 3
    cnn_strides: tuple = (2,)
    cnn_activation: str = 'gelu'
    reconcile: str = 'clean_mean'  # or 'mean', which also averages padding-contaminated edges
    window_tokens: bool = False
    # Transformer
    transformer_layers: int = 1
    transformer_heads: int = 1
    feedforward_dim: int = 512
    attention_radius: int = 16  # feature positions
    transformer_dropout: float = 0.
    # Segments, in feature positions
    segment_min: int = 1
    segment_max: int = 64
    embedding_dim: int = 128
    # Alignment
    temperature: float = .1
    path_normalization: str = 'log_mean_exp'  # or 'log_sum_exp'
    blank_cost: float = 0.
    allow_blanks: bool = True
    blank_ink_threshold: float = .18
    blank_max_ink_fraction: float = 0.
    blank_margin_pixels: int = 1
    shift_weight: float = 0.
    shift_margin: float = .1
    shift_mode: str = 'visual_hinge'
    contrastive_temperature: float = .1
    # Text
    vocab_size: int = 128
    codebook: str = 'dct'
    codebook_seed: int = 1234
    # Optimization
    batch_size: int = 16
    epochs: int = 20
    learning_rate: float = 3e-4
    weight_decay: float = .01
    grad_clip: float = 1.
    use_amp: bool = True
    num_workers: int = 4
    seed: int = 42

    def __post_init__(self):
        object.__setattr__(self, 'cnn_strides', tuple(int(s) for s in self.cnn_strides))
        positive = ('image_height', 'image_width', 'window_width', 'window_stride', 'cnn_channels',
                    'cnn_kernel', 'transformer_layers', 'transformer_heads', 'feedforward_dim',
                    'attention_radius', 'segment_min', 'embedding_dim', 'batch_size', 'epochs')
        if any(getattr(self, name) < 1 for name in positive):
            raise ValueError(f'These settings must be positive: {positive}')
        if not self.cnn_strides or min(self.cnn_strides) < 1 or self.cnn_kernel % 2 == 0:
            raise ValueError('The CNN needs at least one layer, positive strides and an odd kernel')
        if self.segment_max < self.segment_min:
            raise ValueError('segment_max must be at least segment_min')
        if (self.image_width - self.window_width) % self.window_stride or self.window_stride > self.window_width:
            raise ValueError('Windows must cover the image width exactly, without gaps')
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError('temperature must be finite and positive')
        if not math.isfinite(self.blank_cost) or self.blank_cost < 0:
            raise ValueError('blank_cost must be finite and nonnegative')
        if not 0 <= self.blank_max_ink_fraction < 1 or self.blank_margin_pixels < 0:
            raise ValueError('Invalid blank eligibility settings')
        if not math.isfinite(self.shift_weight) or self.shift_weight < 0:
            raise ValueError('shift_weight must be finite and nonnegative')
        if not 0 <= self.shift_margin <= 2:
            raise ValueError('shift_margin must be between 0 and 2 cosine units')
        if not math.isfinite(self.contrastive_temperature) or self.contrastive_temperature <= 0:
            raise ValueError('contrastive_temperature must be finite and positive')
        choices = dict(shift_mode=('visual_hinge', 'text_contrastive'),
                       reconcile=('clean_mean', 'mean'), path_normalization=('log_mean_exp', 'log_sum_exp'),
                       codebook=('dct', 'qr'), cnn_activation=('gelu', 'relu'),
                       resample=('bilinear', 'bicubic', 'lanczos', 'box'))
        for name, allowed in choices.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f'{name} must be one of {allowed}')


def experiment(name, **overrides):
    """E0-E6. Column limits given in positions are rescaled so their width in image pixels stays fixed."""
    base = SpatialBPEConfig()
    changes = {'E0': {}, 'E1': dict(cnn_channels=4), 'E2': dict(cnn_channels=16),
               'E3': dict(cnn_strides=(1,)), 'E4': dict(cnn_strides=(2, 1)),
               'E5': dict(cnn_strides=(2, 1), window_tokens=True, shift_weight=.25),
               'E6': dict(cnn_strides=(2, 1), window_tokens=True, shift_weight=.25,
                          shift_mode='text_contrastive')}
    if name not in changes:
        raise ValueError(f'Unknown experiment {name!r}')
    change = dict(changes[name])
    strides = overrides.get('cnn_strides', change.get('cnn_strides', base.cnn_strides))
    scale = math.prod(base.cnn_strides) / math.prod(strides)
    for field in ('segment_max', 'attention_radius'):
        change[field] = max(1, round(getattr(base, field) * scale))
    if overrides.get('window_tokens', change.get('window_tokens', False)):
        # Keep the default +/- 32 px span in units of window hops.
        hop = overrides.get('window_stride', base.window_stride)
        if hop > 0:
            change['attention_radius'] = max(1, round(base.attention_radius * math.prod(base.cnn_strides) / hop))
    return replace(base, **{**change, **overrides})
