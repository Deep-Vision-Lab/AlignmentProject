"""Exercise the allocated GPUs and NCCL before starting a long training run."""

import os

import torch
import torch.distributed as dist


def main():
    rank = int(os.environ['LOCAL_RANK'])
    world = int(os.environ['WORLD_SIZE'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl')
    try:
        value = torch.full((1024,), rank + 1, device=f'cuda:{rank}')
        expected = world * (world + 1) / 2
        for _ in range(3):
            dist.all_reduce(value)
            torch.cuda.synchronize()
            if not torch.all(value == expected).item():
                raise RuntimeError(f'NCCL all-reduce returned the wrong value on rank {rank}')
            dist.barrier()
            value.fill_(rank + 1)
        print(f'NCCL pre-flight passed on rank {rank}/{world}', flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
