import torch

from notebooks.synthetic_attention import attention_summary, attention_weights, reachable
from spatial_bpe.config import experiment
from spatial_bpe.encoder import SpatialEncoder


def test_weights_are_local_sum_to_one_and_reproduce_the_attention_of_the_model():
    torch.manual_seed(0)
    encoder = SpatialEncoder(experiment('E0')).eval()
    image = torch.randn(1, 128, 1024)
    weight = attention_weights(encoder, image)
    assert torch.allclose(weight.sum(1), torch.ones(512), atol=1e-5)
    assert weight[~reachable(encoder)].max() == 0
    layer, caught = encoder.transformer.layers[0], {}
    handles = [layer.norm1.register_forward_hook(lambda m, a, out: caught.__setitem__('input', out[0])),
               layer.self_attn.register_forward_hook(lambda m, a, out: caught.__setitem__('output', out[0][0]))]
    with torch.no_grad():
        encoder(image[None])        # the ordinary forward, in reading order
        value = torch.nn.functional.linear(caught['input'], layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias).chunk(3, -1)[2]
        expected = layer.self_attn.out_proj(weight @ value)
    [h.remove() for h in handles]
    assert torch.allclose(expected, caught['output'], atol=1e-4)


def test_summary_shares_add_up():
    torch.manual_seed(0)
    encoder = SpatialEncoder(experiment('E0')).eval()
    valid = torch.zeros(512, dtype=torch.bool)
    valid[100:140] = True
    tokens = torch.zeros(512, 126)
    tokens[100:120, 3], tokens[120:140, 5] = 1, 1
    result = attention_summary(encoder, [dict(image=torch.randn(1, 128, 1024), valid=valid, tokens=tokens)])
    for row in result.values():
        assert abs(sum(v for k, v in row.items() if k.startswith('to ')) - 1) < 1e-4
    # 33 reachable positions; the first ink position sees itself and 16 more of its own token
    assert 0 < result['equal weights']['to the same token'] < 20 / 33
