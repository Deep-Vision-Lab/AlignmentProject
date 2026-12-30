import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from notebooks.synthetic_windows import (clear_windows, layer_outputs, layer_reading, load_line, read_window, text_interval,
                                         window_positions, window_start, window_test)
from spatial_bpe.config import experiment
from spatial_bpe.encoder import SpatialEncoder


def encoder():
    torch.manual_seed(0)
    return SpatialEncoder(experiment('E0')).eval()


def line_for(model, seed=0, source='a'):
    g = model.geometry
    tokens = F.one_hot(torch.arange(g.length) // 32 % 5, 126).float()
    valid = torch.arange(g.length) % 16 > 2
    tokens[~valid] = 0
    window = torch.stack([tokens[window_positions(model, w)].sum(0) for w in range(len(g.starts))])
    image = torch.randn(1, 128, 1024, generator=torch.Generator().manual_seed(seed))
    return dict(row=dict(source=source), image=image, tokens=tokens, valid=valid, window=window / window.sum(1, keepdim=True))


def test_windows_count_from_the_right_and_cover_their_own_pixels():
    model = encoder()
    g = model.geometry
    assert window_start(model, 0) == 1024 - 32
    for w in (0, 7, 62):
        p = window_positions(model, w)
        physical = model.physical_positions()[p]
        assert physical.tolist() == list(range(window_start(model, w) // g.stride, window_start(model, w) // g.stride + g.per_window))


def test_layer_outputs_are_the_stages_of_the_unchanged_model():
    model, image = encoder(), line_for(encoder())['image']
    with torch.no_grad():
        final, stages = model(image[None], return_stages=True)
    layers = layer_outputs(model, image)
    assert list(layers) == ['Convolution', 'GELU', 'Attention 1', 'Feed-forward 1', 'LayerNorm', 'Final 128D']
    assert torch.equal(layers['GELU'], stages['transformer_input'][0])
    assert torch.equal(layers['Feed-forward 1'], stages['transformer_layers'][0][0])
    assert torch.equal(layers['LayerNorm'], final[0])
    layer = model.transformer.layers[0]
    with torch.no_grad():
        x = layers['Attention 1']
        assert torch.allclose(x + layer.linear2(F.gelu(layer.linear1(layer.norm2(x)))), layers['Feed-forward 1'], atol=1e-5)
    assert not model.cnn.layers[0]._forward_hooks and not layer.norm2._forward_pre_hooks


def test_window_reading_uses_only_ink_and_finds_a_planted_token():
    model, line, codebook = encoder(), line_for(encoder()), torch.eye(126, 128)
    layers = layer_outputs(model, line['image'])
    with torch.no_grad():
        model.projection.weight.zero_(); model.projection.bias.copy_(codebook[4])
        layers['Final 128D'] = model.projection(layers['LayerNorm'])
    reading = read_window(model, layers, line, codebook, 3)
    ink = line['valid'][window_positions(model, 3)]
    assert int(reading['cosine'].argmax()) == 4 and torch.isclose(reading['cosine'][4], torch.tensor(1.))
    assert (reading['positions'][ink] == 4).all() and (reading['positions'][~ink] == -1).all()
    assert (reading['truth'][~ink] == -1).all()
    assert all(line['window'][w].max() >= .8 for w in clear_windows(line, 3))


def test_layer_reading_is_tested_on_other_source_texts():
    model, codebook = encoder(), torch.eye(126, 128)
    result = layer_reading(model, codebook, [line_for(model, n, source=str(n)) for n in range(4)])
    assert set(result['layers']) == {'Convolution', 'GELU', 'Attention 1', 'Feed-forward 1', 'LayerNorm', 'Final 128D'}
    assert all(0 <= v <= 1 for v in (*result['layers'].values(), result['windows'], result['most_frequent']))


def test_window_test_repeats_read_window_for_every_window_with_a_main_token(tmp_path):
    model, codebook, rows = encoder(), F.normalize(torch.randn(126, 128, generator=torch.Generator().manual_seed(1)), dim=1), []
    (tmp_path / 'images').mkdir(), (tmp_path / 'targets').mkdir()
    for n in range(3):
        line, uid = line_for(model, n), f'line_{n}'
        line['valid'][300 + 40 * n:400] = False     # some windows without ink
        pixels = np.random.default_rng(n).integers(0, 256, (128, 1024), dtype=np.uint8)
        Image.fromarray(pixels).save(tmp_path / 'images' / f'{uid}.png')
        np.savez(tmp_path / 'targets' / f'{uid}.npz', column_vocab=line['tokens'].numpy(), column_valid=line['valid'].numpy(),
                 window_vocab=line['window'].numpy())
        rows.append(dict(uid=uid, source=uid, font_name='Some-Regular.ttf'))
    table = window_test({'model': model}, codebook, tmp_path, rows, batch=2)['model']
    count = 0
    for row in rows:
        line = load_line(tmp_path, row)
        layers = layer_outputs(model, line['image'])
        for w in torch.nonzero(line['window'].max(1).values > .5).flatten().tolist():
            if not line['valid'][window_positions(model, w)].any():
                continue
            cosine, main = read_window(model, layers, line, codebook, w)['cosine'], int(line['window'][w].argmax())
            found = table[(table.uid == row['uid']) & (table.window == w)].iloc[0]
            assert (found.read, found.truth) == (int(cosine.argmax()), main)
            assert found.place == cosine.argsort(descending=True).tolist().index(main) + 1
            assert abs(found.true_cosine - float(cosine[main])) < 1e-5 and abs(found.best_cosine - float(cosine.max())) < 1e-5
            count += 1
    assert count == len(table) > 0


def test_text_interval_redraws_texts_and_not_windows():
    values, texts = np.repeat([0, 1], 500), np.repeat(np.arange(10), 100)
    mean, low, high = text_interval(values, texts)
    assert mean == .5 and low < .3 and high > .7        # ten texts, not a thousand windows
    assert text_interval(np.ones(20), texts[::50]) == (1., 1., 1.)
