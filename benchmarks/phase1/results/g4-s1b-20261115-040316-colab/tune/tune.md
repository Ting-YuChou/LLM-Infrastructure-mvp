# Launch-setting sweep

NVIDIA RTX PRO 6000 Blackwell Server Edition: 188 SMs, 101376 B of shared memory per block, L2 128 MiB, launch tables "sm120".

| kernel | shape | best config | best us | current config | current us | speedup | switch |
|---|---|---|---:|---|---:|---:|---|
| w4a16_tiled | layer=qkv M=1 N=6144 K=4096 | {'tiled_tile': '128x128', 'tiled_grid': 96} | 12.6 | {'tiled_tile': '128x128', 'tiled_grid': 188} | 13.5 | 1.07x | yes |
| w4a16_tiled | layer=qkv M=16 N=6144 K=4096 | {'tiled_tile': '128x128', 'tiled_grid': 96} | 12.8 | {'tiled_tile': '128x128', 'tiled_grid': 188} | 14.3 | 1.11x | yes |
| w4a16_tiled | layer=qkv M=32 N=6144 K=4096 | {'tiled_tile': '128x128', 'tiled_grid': 96} | 15.6 | {'tiled_tile': '128x128', 'tiled_grid': 188} | 17.4 | 1.11x | yes |
| w4a16_tiled | layer=qkv M=48 N=6144 K=4096 | {'tiled_tile': '128x128', 'tiled_grid': 96} | 18.9 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 18.9 | 1.00x |  |
| w4a16_tiled | layer=qkv M=64 N=6144 K=4096 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 22.3 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 22.3 | 1.00x |  |
| w4a16_tiled | layer=qkv M=128 N=6144 K=4096 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 28.8 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 28.8 | 1.00x |  |
| w4a16_tiled | layer=qkv M=256 N=6144 K=4096 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 46.7 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 46.7 | 1.00x |  |
| w4a16_tiled | layer=qkv M=512 N=6144 K=4096 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 88.9 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 88.9 | 1.00x |  |
| w4a16_tiled | layer=o_proj M=1 N=4096 K=4096 | {'tiled_tile': '128x128', 'tiled_grid': 128} | 9.5 | {'tiled_tile': '128x128', 'tiled_grid': 188} | 11.0 | 1.15x | yes |
| w4a16_tiled | layer=o_proj M=16 N=4096 K=4096 | {'tiled_tile': '128x128', 'tiled_grid': 128} | 10.3 | {'tiled_tile': '128x128', 'tiled_grid': 188} | 11.9 | 1.15x | yes |
| w4a16_tiled | layer=o_proj M=32 N=4096 K=4096 | {'tiled_tile': '128x128', 'tiled_grid': 141} | 12.2 | {'tiled_tile': '128x128', 'tiled_grid': 188} | 14.9 | 1.22x | yes |
| w4a16_tiled | layer=o_proj M=48 N=4096 K=4096 | {'tiled_tile': '128x128', 'tiled_grid': 141} | 14.3 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 17.0 | 1.19x | yes |
| w4a16_tiled | layer=o_proj M=64 N=4096 K=4096 | {'tiled_tile': '64x128', 'tiled_grid': 128} | 17.7 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 20.4 | 1.15x | yes |
| w4a16_tiled | layer=o_proj M=128 N=4096 K=4096 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 23.6 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 23.6 | 1.00x |  |
| w4a16_tiled | layer=o_proj M=256 N=4096 K=4096 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 34.4 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 34.4 | 1.00x |  |
| w4a16_tiled | layer=o_proj M=512 N=4096 K=4096 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 62.8 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 62.8 | 1.00x |  |
| w4a16_tiled | layer=gate_up M=1 N=28672 K=4096 | {'tiled_tile': '64x256', 'tiled_grid': 112} | 43.5 | {'tiled_tile': '128x128', 'tiled_grid': 188} | 45.0 | 1.04x | yes |
| w4a16_tiled | layer=gate_up M=16 N=28672 K=4096 | {'tiled_tile': '128x128', 'tiled_grid': 112} | 43.6 | {'tiled_tile': '128x128', 'tiled_grid': 188} | 45.2 | 1.04x | yes |
| w4a16_tiled | layer=gate_up M=32 N=28672 K=4096 | {'tiled_tile': '64x256', 'tiled_grid': 112} | 44.9 | {'tiled_tile': '128x128', 'tiled_grid': 188} | 48.0 | 1.07x | yes |
| w4a16_tiled | layer=gate_up M=48 N=28672 K=4096 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 49.8 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 49.8 | 1.00x |  |
| w4a16_tiled | layer=gate_up M=64 N=28672 K=4096 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 56.0 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 56.0 | 1.00x |  |
| w4a16_tiled | layer=gate_up M=128 N=28672 K=4096 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 103.2 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 103.2 | 1.00x |  |
| w4a16_tiled | layer=gate_up M=256 N=28672 K=4096 | {'large': True, 'tiled_max_rows': 0, 'large_tile': '128x256', 'tiled_grid': 188} | 191.1 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 197.5 | 1.03x | yes |
| w4a16_tiled | layer=gate_up M=512 N=28672 K=4096 | {'large': True, 'tiled_max_rows': 0, 'large_tile': '128x256', 'tiled_grid': 188} | 366.0 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 388.8 | 1.06x | yes |
| w4a16_tiled | layer=down M=1 N=4096 K=14336 | {'tiled_tile': '128x128', 'tiled_grid': 128} | 24.2 | {'tiled_tile': '128x128', 'tiled_grid': 188} | 27.3 | 1.13x | yes |
| w4a16_tiled | layer=down M=16 N=4096 K=14336 | {'tiled_tile': '128x128', 'tiled_grid': 128} | 25.0 | {'tiled_tile': '128x128', 'tiled_grid': 188} | 28.5 | 1.14x | yes |
| w4a16_tiled | layer=down M=32 N=4096 K=14336 | {'tiled_tile': '128x128', 'tiled_grid': 128} | 27.1 | {'tiled_tile': '128x128', 'tiled_grid': 188} | 32.3 | 1.19x | yes |
| w4a16_tiled | layer=down M=48 N=4096 K=14336 | {'tiled_tile': '128x128', 'tiled_grid': 128} | 30.4 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 32.0 | 1.05x | yes |
| w4a16_tiled | layer=down M=64 N=4096 K=14336 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 37.4 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 37.4 | 1.00x |  |
| w4a16_tiled | layer=down M=128 N=4096 K=14336 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 56.3 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 56.3 | 1.00x |  |
| w4a16_tiled | layer=down M=256 N=4096 K=14336 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 100.1 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 100.1 | 1.00x |  |
| w4a16_tiled | layer=down M=512 N=4096 K=14336 | {'large': True, 'tiled_max_rows': 0, 'large_tile': '128x256', 'tiled_grid': 188} | 187.2 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 196.3 | 1.05x | yes |
| decode | B=1 ctx=1024 | {'block_n': 32, 'num_warps': 4, 'num_stages': 1, 'num_splits': 16} | 8.0 | {'block_n': 64, 'num_warps': 8, 'num_stages': 1, 'num_splits': 32} | 9.1 | 1.14x | yes |
| decode | B=1 ctx=4096 | {'block_n': 64, 'num_warps': 8, 'num_stages': 1, 'num_splits': 32} | 16.0 | {'block_n': 64, 'num_warps': 8, 'num_stages': 1, 'num_splits': 32} | 16.0 | 1.00x |  |
| decode | B=16 ctx=1024 | {'block_n': 32, 'num_warps': 4, 'num_stages': 1, 'num_splits': 4} | 48.9 | {'block_n': 32, 'num_warps': 4, 'num_stages': 2, 'num_splits': 8} | 49.3 | 1.01x |  |
| decode | B=32 ctx=1024 | {'block_n': 32, 'num_warps': 4, 'num_stages': 3, 'num_splits': 2} | 93.5 | {'block_n': 32, 'num_warps': 4, 'num_stages': 2, 'num_splits': 4} | 95.0 | 1.02x |  |
| decode | B=64 ctx=1024 | {'block_n': 64, 'num_warps': 8, 'num_stages': 1, 'num_splits': 1} | 179.7 | {'block_n': 128, 'num_warps': 4, 'num_stages': 3, 'num_splits': 2} | 185.9 | 1.03x | yes |
| decode | B=64 ctx=4096 | {'block_n': 128, 'num_warps': 4, 'num_stages': 3, 'num_splits': 1} | 703.6 | {'block_n': 128, 'num_warps': 4, 'num_stages': 3, 'num_splits': 2} | 713.2 | 1.01x |  |
| decode | B=128 ctx=1024 | {'block_n': 32, 'num_warps': 4, 'num_stages': 3, 'num_splits': 1} | 355.9 | {'block_n': 128, 'num_warps': 4, 'num_stages': 3, 'num_splits': 1} | 357.0 | 1.00x |  |
| decode | B=256 ctx=512 | {'block_n': 32, 'num_warps': 8, 'num_stages': 3, 'num_splits': 1} | 359.0 | {'block_n': 128, 'num_warps': 4, 'num_stages': 3, 'num_splits': 1} | 360.8 | 1.01x |  |
| prefill | seqs=1 qlen=1024 | {'block_m': 128, 'block_n': 64, 'num_warps': 8, 'num_stages': 3} | 65.2 | {'block_m': 128, 'block_n': 32, 'num_warps': 4, 'num_stages': 2} | 81.2 | 1.24x | yes |
| prefill | seqs=1 qlen=4096 | {'block_m': 128, 'block_n': 64, 'num_warps': 8, 'num_stages': 2} | 540.0 | {'block_m': 128, 'block_n': 32, 'num_warps': 4, 'num_stages': 2} | 545.4 | 1.01x |  |
| prefill | seqs=4 qlen=1024 | {'block_m': 128, 'block_n': 32, 'num_warps': 4, 'num_stages': 2} | 168.3 | {'block_m': 128, 'block_n': 32, 'num_warps': 4, 'num_stages': 2} | 168.3 | 1.00x |  |
| gemv | layer=qkv N=6144 K=4096 | {'block_n': 32, 'block_k': 128, 'num_warps': 4, 'num_stages': 2} | 35.9 | {'block_n': 32, 'block_k': 128, 'num_warps': 4, 'num_stages': 3} | 36.3 | 1.01x |  |
| gemv | layer=o_proj N=4096 K=4096 | {'block_n': 32, 'block_k': 128, 'num_warps': 4, 'num_stages': 2} | 25.0 | {'block_n': 32, 'block_k': 128, 'num_warps': 4, 'num_stages': 3} | 25.1 | 1.00x |  |
| gemv | layer=gate_up N=28672 K=4096 | {'block_n': 32, 'block_k': 128, 'num_warps': 4, 'num_stages': 2} | 154.3 | {'block_n': 32, 'block_k': 128, 'num_warps': 4, 'num_stages': 3} | 155.2 | 1.01x |  |
| gemv | layer=down N=4096 K=14336 | {'block_n': 32, 'block_k': 256, 'num_warps': 4, 'num_stages': 2} | 79.8 | {'block_n': 32, 'block_k': 128, 'num_warps': 4, 'num_stages': 3} | 80.0 | 1.00x |  |
| gemv | layer=lm_head N=128256 K=4096 | {'block_n': 32, 'block_k': 128, 'num_warps': 8, 'num_stages': 2} | 684.1 | {'block_n': 32, 'block_k': 128, 'num_warps': 4, 'num_stages': 3} | 684.4 | 1.00x |  |
