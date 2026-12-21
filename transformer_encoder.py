"""Bidirectional Transformer over window tokens, not an image patchifier."""
import math

import torch
from torch import nn
from torch.nn import functional as F


PRESETS = {'tiny': (128, 5, 1, 512), 'base': (256, 6, 4, 1024),
           'large': (512, 12, 8, 2048)}


class _SelfAttention(nn.MultiheadAttention):
    """Reference MHA path, including PyTorch 2.0 odd-head eval mask support."""
    def forward(self, query, key, value, key_padding_mask=None, need_weights=False,
                attn_mask=None, average_attn_weights=True, is_causal=False):
        q = query.transpose(0, 1)
        output, weights = F.multi_head_attention_forward(
            q, q, q, self.embed_dim, self.num_heads, self.in_proj_weight, self.in_proj_bias,
            self.bias_k, self.bias_v, self.add_zero_attn, self.dropout,
            self.out_proj.weight, self.out_proj.bias, training=self.training,
            key_padding_mask=key_padding_mask, need_weights=need_weights,
            attn_mask=attn_mask, average_attn_weights=average_attn_weights, is_causal=is_causal)
        return output.transpose(0, 1), weights


class TransformerEncoder(nn.Module):
    def __init__(self, preset='tiny', embedding_dim=None, use_positional_encoding=False, dropout=0.,
                 layers=0, heads=0, attention_mode='global', attention_radius=4,
                 positional_encoding='legacy', relative_bias_max_distance=128,
                 learnable_residual_gates=False, residual_gate_init=.1, feedforward_dim=0):
        super().__init__()
        if preset not in PRESETS:
            raise ValueError(f'Unknown Transformer preset: {preset}')
        dim, depth, preset_heads, mlp = PRESETS[preset]
        depth = layers or depth
        heads = heads or preset_heads
        if depth < 1 or heads < 1:
            raise ValueError('Transformer layers and heads must be positive or zero for the preset')
        self.dim = dim if embedding_dim is None else embedding_dim
        if self.dim % heads:
            raise ValueError('embedding_dim must be divisible by attention heads')
        mlp = feedforward_dim or mlp  # 0 keeps the preset width
        self.heads, self.feedforward_dim = heads, mlp
        if attention_mode not in {'global', 'local'} or attention_radius < 1:
            raise ValueError('attention_mode must be global or local with positive radius')
        if positional_encoding not in {'legacy', 'none', 'absolute', 'relative_bias'}:
            raise ValueError('positional_encoding must be legacy, none, absolute or relative_bias')
        if relative_bias_max_distance < attention_radius:
            raise ValueError('relative_bias_max_distance must cover the local radius')
        self.attention_mode, self.attention_radius = attention_mode, attention_radius
        self.positional_encoding = positional_encoding
        self.relative_bias_max_distance = relative_bias_max_distance
        if not math.isfinite(residual_gate_init) or residual_gate_init < 0:
            raise ValueError('residual_gate_init must be finite and nonnegative')
        self.learnable_residual_gates = learnable_residual_gates
        self.use_positional_encoding = (use_positional_encoding if positional_encoding == 'legacy'
                                        else positional_encoding == 'absolute')
        # Construct each layer independently; no cloned initial parameters.
        self.layers = nn.ModuleList()
        for _ in range(depth):
            layer = nn.TransformerEncoderLayer(self.dim, heads, mlp, dropout,
                                                activation='gelu', batch_first=True, norm_first=True)
            layer.self_attn = _SelfAttention(self.dim, heads, dropout=dropout, batch_first=True)
            self.layers.append(layer)
        self.attention_gates = (nn.ParameterList([nn.Parameter(torch.tensor(float(residual_gate_init)))
                           for _ in range(depth)]) if learnable_residual_gates else None)
        self.ffn_gates = (nn.ParameterList([nn.Parameter(torch.tensor(float(residual_gate_init)))
                           for _ in range(depth)]) if learnable_residual_gates else None)
        # Old global/no-position checkpoints have no additional parameters.
        self.relative_bias = (nn.ParameterList([
            nn.Parameter(torch.zeros(heads, 2 * relative_bias_max_distance + 1))
            for _ in range(depth)]) if positional_encoding == 'relative_bias' else None)
        self.norm = nn.LayerNorm(self.dim)

    def _attention_mask(self, valid, length, layer_index, dtype, device):
        if self.attention_mode == 'global' and self.relative_bias is None:
            return None
        positions = torch.arange(length, device=device)
        delta = positions[None, :] - positions[:, None]  # key - query in RTL reading order
        if self.relative_bias is None:
            bias = torch.zeros(self.heads, length, length, device=device, dtype=dtype)
        else:
            clipped = delta.clamp(-self.relative_bias_max_distance,
                                  self.relative_bias_max_distance)
            bias = self.relative_bias[layer_index][:, clipped + self.relative_bias_max_distance].to(dtype)
        if valid is None:
            valid = torch.ones(1, length, dtype=torch.bool, device=device)
        allowed = valid[:, None, :].expand(-1, length, -1).clone()
        if self.attention_mode == 'local':
            allowed &= (delta.abs() <= self.attention_radius)[None]
        # Padded queries are ignored downstream. Give them one valid key so
        # softmax never sees an all-masked row at the sequence boundary.
        invalid_queries = ~valid
        if invalid_queries.any():
            allowed[invalid_queries] = False
            batch, query = invalid_queries.nonzero(as_tuple=True)
            allowed[batch, query, valid.float().argmax(-1)[batch]] = True
        return bias[None].expand(len(valid), -1, -1, -1).masked_fill(
            ~allowed[:, None], -1e4).reshape(len(valid) * self.heads, length, length)

    def forward(self, tokens, token_valid=None, return_diagnostics=False,
                return_layer_features=False):
        if token_valid is not None:
            if token_valid.shape != tokens.shape[:2] or not token_valid.any(dim=1).all():
                raise ValueError('Each sequence needs at least one valid token')
            tokens = tokens.masked_fill(~token_valid[..., None], 0.)
        if self.use_positional_encoding:
            position = torch.arange(tokens.shape[1], device=tokens.device, dtype=tokens.dtype)[:, None]
            frequency = torch.exp(torch.arange(0, self.dim, 2, device=tokens.device, dtype=tokens.dtype)
                                  * (-math.log(10000.) / self.dim))
            pe = torch.zeros_like(tokens[0])
            pe[:, 0::2], pe[:, 1::2] = torch.sin(position * frequency), torch.cos(position * frequency)[:, :self.dim // 2]
            tokens = tokens + pe
        # Explicit layer arithmetic avoids the version-dependent fused inference
        # fastpath; parameters and pre-norm Transformer math are unchanged.
        mask = ~token_valid if token_valid is not None else None
        diagnostics = []
        layer_features = []
        residual_norms = []
        for index, layer in enumerate(self.layers):
            before = tokens
            normalized = layer.norm1(tokens)
            attention_mask = self._attention_mask(token_valid, tokens.shape[1], index,
                                                  normalized.dtype, normalized.device)
            attention, weights = layer.self_attn(
                normalized, normalized, normalized,
                key_padding_mask=mask if attention_mask is None else None,
                attn_mask=attention_mask, need_weights=return_diagnostics,
                average_attn_weights=False)
            attention_update = layer.dropout1(attention)
            tokens = tokens + (self.attention_gates[index] if self.attention_gates is not None else 1.) * attention_update
            hidden = layer.linear2(layer.dropout(layer.activation(layer.linear1(layer.norm2(tokens)))))
            ffn_update = layer.dropout2(hidden)
            tokens = tokens + (self.ffn_gates[index] if self.ffn_gates is not None else 1.) * ffn_update
            with torch.no_grad():
                active = token_valid if token_valid is not None else torch.ones(
                    tokens.shape[:2], dtype=torch.bool, device=tokens.device)
                residual_norms.append(dict(input=float(before.detach()[active].float().norm(dim=-1).mean()),
                                           attention=float(attention_update.detach()[active].float().norm(dim=-1).mean()),
                                           ffn=float(ffn_update.detach()[active].float().norm(dim=-1).mean()),
                                           output=float(tokens.detach()[active].float().norm(dim=-1).mean())))
            if return_layer_features:
                layer_features.append(tokens.detach())
            if return_diagnostics:
                q, k, v = F.linear(normalized, layer.self_attn.in_proj_weight,
                                   layer.self_attn.in_proj_bias).chunk(3, dim=-1)
                diagnostics.append(dict(attention=weights.detach(), q=q.detach(), k=k.detach(),
                                        v=v.detach(), before=before.detach(), after=tokens.detach(),
                                        attention_update_norm=attention_update.detach().float().norm(dim=-1),
                                        ffn_update_norm=ffn_update.detach().float().norm(dim=-1)))
        result = self.norm(tokens)
        self.last_residual_norms = residual_norms
        if return_layer_features:
            return result, diagnostics, tuple(layer_features)
        return (result, diagnostics) if return_diagnostics else result
