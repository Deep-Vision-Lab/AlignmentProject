"""The NCCL preflight must check each reduction before resetting its input."""

import pytest
import torch

from scripts.train import gpu_ddp_preflight


@pytest.mark.parametrize('rank', [0, 1])
def test_preflight_checks_reduced_value_before_reset(monkeypatch, rank):
    monkeypatch.setenv('LOCAL_RANK', str(rank))
    monkeypatch.setenv('WORLD_SIZE', '2')
    original_full = torch.full
    monkeypatch.setattr(torch, 'full', lambda shape, fill, device: original_full(shape, fill))
    monkeypatch.setattr(torch.cuda, 'set_device', lambda *_: None)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    monkeypatch.setattr(gpu_ddp_preflight.dist, 'init_process_group', lambda *_: None)
    monkeypatch.setattr(gpu_ddp_preflight.dist, 'destroy_process_group', lambda: None)
    monkeypatch.setattr(gpu_ddp_preflight.dist, 'barrier', lambda: None)
    calls = []

    def reduce(value):
        assert torch.all(value == rank + 1)
        value.fill_(3)
        calls.append(1)

    monkeypatch.setattr(gpu_ddp_preflight.dist, 'all_reduce', reduce)
    gpu_ddp_preflight.main()
    assert len(calls) == 3


def test_preflight_rejects_bad_collective(monkeypatch):
    monkeypatch.setenv('LOCAL_RANK', '0')
    monkeypatch.setenv('WORLD_SIZE', '2')
    original_full = torch.full
    monkeypatch.setattr(torch, 'full', lambda shape, fill, device: original_full(shape, fill))
    monkeypatch.setattr(torch.cuda, 'set_device', lambda *_: None)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    monkeypatch.setattr(gpu_ddp_preflight.dist, 'init_process_group', lambda *_: None)
    monkeypatch.setattr(gpu_ddp_preflight.dist, 'destroy_process_group', lambda: None)
    monkeypatch.setattr(gpu_ddp_preflight.dist, 'all_reduce', lambda value: value.fill_(4))
    with pytest.raises(RuntimeError, match='wrong value'):
        gpu_ddp_preflight.main()
