"""The diagnostic plot must consume the matcher's accepted-region schema."""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np

from evaluate import match_features
import torch


def test_evaluator_import_preserves_selected_matplotlib_backend():
    result = subprocess.run(
        [sys.executable, '-c',
         'import evaluate; import matplotlib; print(matplotlib.get_backend())'],
        cwd=Path(__file__).parents[1],
        env=dict(os.environ, MPLBACKEND='svg'),
        check=True, capture_output=True, text=True,
    )
    assert result.stdout.strip().lower() == 'svg'


def test_heatmap_plots_accepted_matcher_pairs():
    path = Path(__file__).parents[1] / 'notebooks/font_adversarial_diagnostics.ipynb'
    cells = json.loads(path.read_text())['cells']
    source = next(''.join(c['source']) for c in cells
                  if c['cell_type'] == 'code' and
                  ''.join(c['source']).startswith('def plot_match_heatmap('))
    function = ast.parse(source).body[0]
    namespace = {'plt': plt}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), namespace)
    vectors = torch.eye(8)
    physical = np.arange(8)
    match = match_features(vectors, vectors, physical, physical)
    assert match['regions'], 'Exercise a nonempty accepted path, which previously raised KeyError'
    fig, ax = namespace['plot_match_heatmap'](match, 'diagnostic')
    try:
        assert len(ax.lines) == len(match['regions'])
        for line, region in zip(ax.lines, match['regions']):
            np.testing.assert_array_equal(line.get_xdata(), [j for i, j in region['pairs']])
            np.testing.assert_array_equal(line.get_ydata(), [i for i, j in region['pairs']])
        assert ax.get_title() == 'diagnostic'
    finally:
        plt.close(fig)
