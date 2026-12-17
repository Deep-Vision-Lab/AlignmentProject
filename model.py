"""Line -> windows -> CNN -> Transformer -> context or fused unit vectors."""
import torch
from torch import nn
from torch.nn import functional as F

from cnn_encoder import CNNEncoder
from transformer_encoder import TransformerEncoder
from window_geometry import window_starts
from font_adversarial import reverse_gradient, eligible_font_windows


def extract_windows(images, window_width=32, stride=16):
    """[B,C,H,W] -> [B,T,C,H,window_width], physical left-to-right order."""
    if images.ndim != 4 or window_width < 1 or stride < 1 or images.shape[-1] < window_width:
        raise ValueError('Require [B,C,H,W], positive stride/window and W >= window_width')
    return images.unfold(-1, window_width, stride).permute(0, 3, 1, 2, 4).contiguous()


def validate_fusion_config(fusion_mode='concat', use_gated_fusion=0):
    if fusion_mode not in ('concat', 'sum', 'none'):
        raise ValueError('fusion_mode must be concat, sum or none')
    if use_gated_fusion not in (0, 1, False, True):
        raise ValueError('use_gated_fusion must be 0 or 1')
    gated = bool(use_gated_fusion)
    if fusion_mode == 'concat' and gated:
        raise ValueError('Invalid fusion configuration: concat + gate ON is unsupported')
    if fusion_mode == 'none' and gated:
        raise ValueError('Context-only fusion_mode=none cannot use an external gate')
    return fusion_mode, gated


class SelectableFusion(nn.Module):
    def __init__(self, local_dim, context_dim, output_dim, mode='concat', use_gated_fusion=0):
        super().__init__()
        self.mode, self.use_gated_fusion = validate_fusion_config(mode, use_gated_fusion)
        self.local_projection = nn.Identity()
        self.context_projection = nn.Identity()
        self.concat_projection = None
        self.gate_mlp = None
        if self.mode == 'concat':
            self.concat_projection = nn.Linear(local_dim + context_dim, output_dim)
        else:
            if local_dim != output_dim:
                self.local_projection = nn.Linear(local_dim, output_dim)
            if context_dim != output_dim:
                self.context_projection = nn.Linear(context_dim, output_dim)
            if self.use_gated_fusion:
                self.gate_mlp = nn.Sequential(
                    nn.Linear(2 * output_dim, output_dim),
                    nn.GELU(),
                    nn.Linear(output_dim, output_dim),
                )

    def forward(self, local, context):
        if self.mode == 'concat':
            return self.concat_projection(torch.cat((local, context), dim=-1)), None
        local_projected = self.local_projection(local)
        context_projected = self.context_projection(context)
        if not self.use_gated_fusion:
            return local_projected + context_projected, None
        gate = torch.sigmoid(self.gate_mlp(torch.cat((local_projected, context_projected), dim=-1)))
        return local_projected + gate * context_projected, gate


def _gate_stats(gate):
    if gate is None:
        return None
    detached = gate.detach().float()
    return dict(mean=float(detached.mean()), std=float(detached.std(unbiased=False)),
                min=float(detached.min()), max=float(detached.max()))


class AlignmentModel(nn.Module):
    def __init__(self, cnn_type='resnet18', transformer_type='tiny', embedding_dim=128,
                 window_width=32, stride=16, pretrained_cnn=True, use_positional_encoding=False,
                 input_channels=1, local_dropout=.10, transformer_dropout=0., rtl=True,
                 fusion_mode='concat', use_gated_fusion=0, transformer_layers=0,
                 transformer_heads=0, cnn_layers=3, variable_length_windows=False,
                 font_adversarial=False, font_domain_count=0, font_feature_source='local',
                 font_classifier_hidden_dim=128, attention_mode='global', attention_radius=4,
                 positional_encoding='legacy', relative_bias_max_distance=128,
                 alignment_embedding='fused', character_projection_dim=96,
                 font_projection_dim=32, disentangled_font_mode='disabled',
                 normal_font_level='line', adversarial_font_level='window',
                 font_blank_confidence=.8, font_min_ink_pixels=8,
                 font_pooling='mean', learnable_residual_gates=False,
                 residual_gate_init=.1, adversarial_font_pooling='window',
                 adversarial_gru_hidden_dim=128, adversarial_gru_layers=2,
                 character_subspace_mode='none', character_inventory=''):
        super().__init__()
        self.window_width, self.stride, self.rtl = window_width, stride, rtl
        self.variable_length_windows = variable_length_windows
        self.fusion_mode, self.use_gated_fusion = validate_fusion_config(fusion_mode, use_gated_fusion)
        if alignment_embedding not in {'fused', 'context', 'character'} or (fusion_mode == 'none') != (alignment_embedding in {'context', 'character'}):
            raise ValueError('fusion_mode=none requires context or character alignment; fused alignment requires fusion')
        self.alignment_embedding = alignment_embedding
        self.disentangled_font_mode = disentangled_font_mode
        self.normal_font_level, self.adversarial_font_level = normal_font_level, adversarial_font_level
        if adversarial_font_pooling not in {'window', 'gru'} or adversarial_gru_hidden_dim < 1 or adversarial_gru_layers < 1:
            raise ValueError('Invalid adversarial font pooling or GRU dimensions')
        if adversarial_font_pooling == 'gru' and adversarial_font_level != 'line':
            raise ValueError('GRU adversarial pooling requires line-level font loss')
        self.adversarial_font_pooling = adversarial_font_pooling
        self.font_mask_config = type('FontMaskConfig', (), dict(font_blank_confidence=font_blank_confidence,
                                                               font_min_ink_pixels=font_min_ink_pixels))()
        if font_pooling != 'mean':
            raise ValueError('Only masked mean font pooling is supported')
        self.cnn = CNNEncoder(cnn_type, embedding_dim, pretrained_cnn, input_channels,
                              local_dropout, num_layers=cnn_layers)
        self.transformer = TransformerEncoder(transformer_type, embedding_dim,
                                               use_positional_encoding, transformer_dropout,
                                               transformer_layers, transformer_heads,
                                               attention_mode, attention_radius, positional_encoding,
                                               relative_bias_max_distance, learnable_residual_gates,
                                               residual_gate_init)
        self.fusion = (SelectableFusion(embedding_dim, self.transformer.dim, embedding_dim,
                                       self.fusion_mode, self.use_gated_fusion)
                       if fusion_mode != 'none' else None)
        self.fusion_norm = nn.LayerNorm(embedding_dim) if fusion_mode != 'none' else None
        self.character_projection = (nn.Linear(self.transformer.dim, character_projection_dim)
                                     if alignment_embedding == 'character' else None)
        self.character_subspace_mode = character_subspace_mode
        if character_subspace_mode == 'dct':
            if self.character_projection is None:
                raise ValueError('DCT subspace requires a character projection')
            from text_embedding import ARABIC_LETTERS, dct_character_basis
            _, basis = dct_character_basis(character_projection_dim,
                                           character_inventory or ARABIC_LETTERS)
            self.register_buffer('character_subspace_basis', basis)
        elif character_subspace_mode != 'none':
            raise ValueError('Unknown character subspace mode')
        self.font_projection = (nn.Linear(self.transformer.dim, font_projection_dim)
                                if alignment_embedding == 'character' else None)
        if self.font_projection is not None and disentangled_font_mode not in {'normal', 'both'}:
            self.font_projection.requires_grad_(False)  # No normal-font objective reaches this head.
        if disentangled_font_mode != 'disabled' and (alignment_embedding != 'character' or font_domain_count < 2):
            raise ValueError('Disentangled font heads require character alignment and two domains')
        self.normal_font_classifier = (nn.Sequential(
            nn.Linear(font_projection_dim, font_classifier_hidden_dim), nn.ReLU(),
            nn.Linear(font_classifier_hidden_dim, font_domain_count))
            if disentangled_font_mode in {'normal', 'both'} else None)
        self.adversarial_font_gru = (nn.GRU(character_projection_dim, adversarial_gru_hidden_dim,
                                           adversarial_gru_layers, batch_first=True)
                                     if disentangled_font_mode in {'adversarial', 'both'}
                                     and adversarial_font_pooling == 'gru' else None)
        self.adversarial_font_classifier = (nn.Sequential(
            nn.Linear(adversarial_gru_hidden_dim if self.adversarial_font_gru is not None
                      else character_projection_dim, font_classifier_hidden_dim), nn.ReLU(),
            nn.Linear(font_classifier_hidden_dim, font_domain_count))
            if disentangled_font_mode in {'adversarial', 'both'} else None)
        self.font_classifiers = nn.ModuleDict()
        if font_adversarial:
            if font_domain_count < 2 or font_feature_source == 'disabled' or (
                    fusion_mode == 'none' and font_feature_source in {'fused', 'local_fused'}):
                raise ValueError('Font classifier needs two domains and an available feature source')
            sources = (('local', 'fused') if font_feature_source == 'local_fused' else
                       ('local', 'context') if font_feature_source == 'both' else
                       (font_feature_source,))
            for source in sources:
                dim = self.transformer.dim if source == 'context' else embedding_dim
                self.font_classifiers[source] = nn.Sequential(
                    nn.Linear(dim, font_classifier_hidden_dim), nn.ReLU(),
                    nn.Linear(font_classifier_hidden_dim, font_domain_count))

    def forward(self, images, token_valid=None, valid_widths=None, space_confidence=None,
                window_tensors=None, font_grl_coefficient=None, return_attention=False,
                return_layer_features=False, font_ink_pixels=None):
        if isinstance(images, (list, tuple)):
            if not self.variable_length_windows:
                raise ValueError('Ragged image batches require variable_length_windows')
            if not images or token_valid is not None or valid_widths is not None:
                raise ValueError('Ragged images carry their own exact valid-window lengths')
            starts = [window_starts(x.shape[-1], self.window_width, self.stride, shift_last=True)
                      for x in images]
            if any(x.ndim != 3 or x.shape[0] != images[0].shape[0] for x in images):
                raise ValueError('Ragged lines need [C,H,W] with consistent channels')
            if window_tensors is not None:
                if len(window_tensors) != len(images) or any(
                        tuple(w.shape) != (len(row), x.shape[0], x.shape[1], self.window_width)
                        for w, x, row in zip(window_tensors, images, starts)):
                    raise ValueError('Pre-extracted windows disagree with image/window geometry')
                window_rows = window_tensors
            else:
                window_rows = [torch.stack([x[..., s:s+self.window_width] for s in row])
                               for x, row in zip(images, starts)]
            # No artificial sequence enters the CNN, including its BatchNorm.
            lengths = [len(row) for row in starts]
            if len({x.shape[-2] for x in images}) == 1:
                locals_ = list(self.cnn(torch.cat(window_rows)).split(lengths))
            else:
                # Full-height windows can differ in height; encode each real
                # line without resizing or inserting artificial CNN pixels.
                locals_ = [self.cnn(row) for row in window_rows]
            if self.rtl:
                locals_ = [x.flip(0) for x in locals_]
                starts = [list(reversed(row)) for row in starts]
            local = torch.nn.utils.rnn.pad_sequence(locals_, batch_first=True)
            valid = torch.arange(local.shape[1], device=local.device)[None] < torch.tensor(lengths, device=local.device)[:, None]
            physical_rows = [torch.arange(n-1, -1, -1, device=local.device) if self.rtl
                             else torch.arange(n, device=local.device) for n in lengths]
            physical = torch.nn.utils.rnn.pad_sequence(physical_rows, batch_first=True, padding_value=-1)
            starts_tensor = torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(row, device=local.device) for row in starts], batch_first=True, padding_value=-1)
            if space_confidence is None:
                confidence = local.new_zeros(valid.shape)
            else:
                if len(space_confidence) != len(images):
                    raise ValueError('One space-confidence row is required per image')
                rows = [torch.as_tensor(row, device=local.device, dtype=local.dtype) for row in space_confidence]
                if any(len(row) != n for row, n in zip(rows, lengths)):
                    raise ValueError('Space-confidence length must match real window count')
                confidence = torch.nn.utils.rnn.pad_sequence(
                    [row.flip(0) if self.rtl else row for row in rows], batch_first=True)
            return self._finish(local, valid, physical, starts_tensor, confidence,
                                font_grl_coefficient, return_attention, return_layer_features, font_ink_pixels)
        windows = extract_windows(images, self.window_width, self.stride)
        b, t, c, h, w = windows.shape
        # One projection/dropout draw; the SAME local tensor feeds both branches.
        valid = torch.ones((b, t), dtype=torch.bool, device=images.device) if token_valid is None else token_valid.bool().to(images.device)
        if valid.shape != (b, t):
            raise ValueError('token_valid must match physical [B,T] window grid')
        if valid_widths is not None:
            widths = torch.as_tensor(valid_widths, device=images.device)
            if widths.shape != (b,) or (widths > images.shape[-1]).any() or (widths < self.window_width).any():
                raise ValueError('valid_widths must give an unpadded width >= window_width for each line')
            # Partial boundary windows are excluded, never filled with artificial pixels.
            valid = valid & (torch.arange(t, device=images.device)[None] * self.stride + self.window_width <= widths[:, None])
        if not valid.any(dim=1).all():
            raise ValueError('Each line requires at least one fully valid physical window')
        if valid.all():
            local = self.cnn(windows.reshape(b * t, c, h, w)).reshape(b, t, -1)
        else:
            encoded = self.cnn(windows[valid])  # padding cannot affect CNN BatchNorm statistics
            local = encoded.new_zeros(b, t, encoded.shape[-1])
            local[valid] = encoded
        physical = torch.arange(t, device=images.device).expand(b, -1)
        physical = physical.masked_fill(~valid, -1)
        if self.rtl:
            local, valid, physical = local.flip(1), valid.flip(1), physical.flip(1)
        starts_tensor = physical.clamp_min(0) * self.stride
        starts_tensor = starts_tensor.masked_fill(~valid, -1)
        confidence = local.new_zeros(valid.shape) if space_confidence is None else torch.as_tensor(
            space_confidence, device=local.device, dtype=local.dtype)
        if confidence.shape != valid.shape:
            raise ValueError('Space-confidence shape must match token validity')
        if self.rtl and space_confidence is not None:
            confidence = confidence.flip(1)
        return self._finish(local, valid, physical, starts_tensor, confidence,
                            font_grl_coefficient, return_attention, return_layer_features, font_ink_pixels)

    def _finish(self, local, valid, physical, starts_tensor, confidence,
                font_grl_coefficient=None, return_attention=False, return_layer_features=False,
                font_ink_pixels=None):
        encoded = self.transformer(local, valid, return_diagnostics=return_attention,
                                   return_layer_features=return_layer_features)
        if return_layer_features:
            context_pre_l2, attention_diagnostics, intermediate = encoded
            layer_features = dict(cnn=local.detach(), **{
                f'layer_{index}': value for index, value in enumerate(intermediate, 1)})
        else:
            context_pre_l2, attention_diagnostics = encoded if return_attention else (encoded, None)
            layer_features = None
        context = (F.normalize(context_pre_l2.float(), dim=-1)
                   if self.alignment_embedding in {'context', 'character'} else context_pre_l2)
        character_pre_l2 = (self.character_projection(context_pre_l2)
                            if self.character_projection is not None else None)
        if character_pre_l2 is not None and self.character_subspace_mode == 'dct':
            basis = self.character_subspace_basis
            # Mathematically orthogonal projector onto the fixed text span.
            character_pre_l2 = (character_pre_l2.float() @ basis) @ basis.T
        character = F.normalize(character_pre_l2.float(), dim=-1) if character_pre_l2 is not None else None
        font = self.font_projection(context_pre_l2) if self.font_projection is not None else None
        if self.fusion is None:
            fused = pre_l2 = gate = None
            alignment, alignment_pre_l2 = ((character, character_pre_l2)
                                           if character is not None else (context, context_pre_l2))
        else:
            combined, gate = self.fusion(local, context)
            pre_l2 = self.fusion_norm(combined)
            fused = F.normalize(pre_l2.float(), dim=-1)
            alignment, alignment_pre_l2 = fused, pre_l2
        representations = dict(local=local, context=context, fused=fused)
        font_logits = ({source: head(reverse_gradient(representations[source], font_grl_coefficient))
                        for source, head in self.font_classifiers.items()}
                       if font_grl_coefficient is not None else {})
        font_eligible = (eligible_font_windows(dict(token_valid=valid, space_confidence=confidence,
                          physical_window_indices=physical), self.font_mask_config, font_ink_pixels)
                         if self.disentangled_font_mode != 'disabled' else None)
        disentangled_logits = {}
        if self.normal_font_classifier is not None:
            normal_input = (font if self.normal_font_level == 'window' else
                            (font * font_eligible[..., None]).sum(1) /
                            font_eligible.sum(1, keepdim=True).clamp_min(1))
            disentangled_logits['normal'] = self.normal_font_classifier(normal_input)
        if self.adversarial_font_classifier is not None:
            coefficient = 0. if font_grl_coefficient is None else font_grl_coefficient
            if self.adversarial_font_gru is not None:
                # Select eligible windows in the existing RTL reading order. Empty
                # lines use a dummy zero step and are excluded by the loss mask.
                rows = [character[i, font_eligible[i]] for i in range(len(character))]
                lengths = [max(len(row), 1) for row in rows]
                padded = torch.nn.utils.rnn.pad_sequence(
                    [row if len(row) else character.new_zeros(1, character.shape[-1])
                     for row in rows], batch_first=True)
                reversed_rows = reverse_gradient(padded, coefficient)
                packed = torch.nn.utils.rnn.pack_padded_sequence(
                    reversed_rows, lengths, batch_first=True, enforce_sorted=False)
                _, hidden = self.adversarial_font_gru(packed)
                adversarial_input = hidden[-1]
            else:
                adversarial_input = (character if self.adversarial_font_level == 'window' else
                                     (character * font_eligible[..., None]).sum(1) /
                                     font_eligible.sum(1, keepdim=True).clamp_min(1))
                adversarial_input = reverse_gradient(adversarial_input, coefficient)
            disentangled_logits['adversarial'] = self.adversarial_font_classifier(adversarial_input)
        return dict(local=local, context=context, fused=fused, fused_pre_l2=pre_l2,
                    alignment=alignment, alignment_pre_l2=alignment_pre_l2,
                    alignment_embedding=self.alignment_embedding,
                    character=character, character_pre_l2=character_pre_l2, font=font,
                    disentangled_font_logits=disentangled_logits, font_eligible=font_eligible,
                    token_valid=valid, physical_window_indices=physical,
                    window_starts=starts_tensor, space_confidence=confidence,
                    fusion_gate=gate, fusion_gate_stats=_gate_stats(gate[valid] if gate is not None else None),
                    font_logits=font_logits, attention_diagnostics=attention_diagnostics,
                    layer_features=layer_features)
