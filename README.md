# wgpu compute demo

A small Rust/wgpu CLI that burns GPU time with a simple `f32` matrix multiply and pads GPU-visible memory allocation to a requested target.

## List/select GPUs

```bash
cargo run --release -- --list-gpus
```

The list prints short names like `gpu0`, plus aliases like `rx6600` or `rtx3060-0`.

Selection examples:

```bash
# wgpu's default adapter selection
cargo run --release -- --gpu default --vram-mib 1024 --seconds 5 --n 1024 --submit-batch 16

# all listed GPUs in parallel; --vram-mib is per GPU
cargo run --release -- --gpu all --vram-mib 1024 --seconds 5 --n 1024 --submit-batch 16

# selected subset by short name or alias
cargo run --release -- --gpu gpu0,gpu1 --vram-mib 1024 --seconds 5 --n 1024 --submit-batch 16
cargo run --release -- --gpu rx6600 --vram-mib 1024 --seconds 5 --n 1024 --submit-batch 16
```

## Useful knobs

- `--gpu`: `default`, `all`, or comma-separated short names/aliases from `--list-gpus`.
- `--vram-mib`: approximate total GPU-visible allocation target **per selected GPU**. Includes matrices A/B/C plus padding buffers.
- `--seconds`: timed compute duration.
- `--n`: matrix dimension for `C = A x B`; each dispatch costs roughly `2*N^3` FLOPs.
- `--submit-batch`: dispatches to submit before waiting for the GPU. Higher reduces CPU overhead but can overshoot `--seconds`.
- `--verify`: read back the result and compare to CPU matmul. Use small `--n`.
- `--touch-padding=false`: allocate padding buffers without clearing them on the GPU.
- `--list-gpus` / `--list-adapters`: print available GPUs and selection examples.

Example smoke test:

```bash
cargo run -- --seconds 0.05 --vram-mib 32 --n 64 --verify
```
