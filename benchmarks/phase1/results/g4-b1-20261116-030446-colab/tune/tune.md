# Launch-setting sweep

NVIDIA RTX PRO 6000 Blackwell Server Edition: 188 SMs, 101376 B of shared memory per block, L2 128 MiB, launch tables "sm120".

| kernel | shape | best config | best us | current config | current us | speedup | switch |
|---|---|---|---:|---|---:|---:|---|
| w4a16_tiled | layer=qkv M=1 N=6144 K=4096 | {'tiled_tile': '128x128', 'tiled_grid': 96} | 12.7 | {'tiled_tile': '128x128', 'tiled_grid': 96} | 12.7 | 1.00x |  |
| w4a16_tiled | layer=qkv M=16 N=6144 K=4096 | {'tiled_tile': '128x128', 'tiled_grid': 96} | 13.0 | {'tiled_tile': '128x128', 'tiled_grid': 96} | 13.0 | 1.00x |  |
| w4a16_tiled | layer=qkv M=32 N=6144 K=4096 | {'tiled_tile': '128x128', 'tiled_grid': 96} | 16.1 | {'tiled_tile': '128x128', 'tiled_grid': 96} | 16.1 | 1.00x |  |
| w4a16_tiled | layer=qkv M=48 N=6144 K=4096 | {'tiled_tile': '128x128', 'tiled_grid': 96} | 18.9 | {'tiled_tile': '128x128', 'tiled_grid': 96} | 18.9 | 1.00x |  |
| w4a16_tiled | layer=qkv M=64 N=6144 K=4096 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 22.2 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 22.2 | 1.00x |  |
| w4a16_tiled | layer=qkv M=128 N=6144 K=4096 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 28.7 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 28.7 | 1.00x |  |
| w4a16_tiled | layer=qkv M=256 N=6144 K=4096 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 46.4 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 46.4 | 1.00x |  |
| w4a16_tiled | layer=qkv M=512 N=6144 K=4096 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 88.2 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 88.2 | 1.00x |  |
| w4a16_tiled | layer=o_proj M=1 N=4096 K=4096 | {'tiled_tile': '128x128', 'tiled_grid': 141} | 9.5 | {'tiled_tile': '128x128', 'tiled_grid': 128} | 9.5 | 1.00x |  |
| w4a16_tiled | layer=o_proj M=16 N=4096 K=4096 | {'tiled_tile': '128x128', 'tiled_grid': 141} | 10.3 | {'tiled_tile': '128x128', 'tiled_grid': 128} | 10.3 | 1.00x |  |
| w4a16_tiled | layer=o_proj M=32 N=4096 K=4096 | {'tiled_tile': '128x128', 'tiled_grid': 141} | 12.2 | {'tiled_tile': '128x128', 'tiled_grid': 128} | 12.2 | 1.00x |  |
| w4a16_tiled | layer=o_proj M=48 N=4096 K=4096 | {'tiled_tile': '128x128', 'tiled_grid': 141} | 14.3 | {'tiled_tile': '128x128', 'tiled_grid': 128} | 14.3 | 1.00x |  |
| w4a16_tiled | layer=o_proj M=64 N=4096 K=4096 | {'tiled_tile': '64x128', 'tiled_grid': 128} | 17.6 | {'tiled_tile': '64x128', 'tiled_grid': 128} | 17.6 | 1.00x |  |
| w4a16_tiled | layer=o_proj M=128 N=4096 K=4096 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 23.5 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 23.5 | 1.00x |  |
| w4a16_tiled | layer=o_proj M=256 N=4096 K=4096 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 34.3 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 34.3 | 1.00x |  |
| w4a16_tiled | layer=o_proj M=512 N=4096 K=4096 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 62.5 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 62.5 | 1.00x |  |
| w4a16_tiled | layer=gate_up M=1 N=28672 K=4096 | {'tiled_tile': '64x256', 'tiled_grid': 112} | 43.5 | {'tiled_tile': '128x128', 'tiled_grid': 112} | 43.5 | 1.00x |  |
| w4a16_tiled | layer=gate_up M=16 N=28672 K=4096 | {'tiled_tile': '128x128', 'tiled_grid': 112} | 43.6 | {'tiled_tile': '128x128', 'tiled_grid': 112} | 43.6 | 1.00x |  |
| w4a16_tiled | layer=gate_up M=32 N=28672 K=4096 | {'tiled_tile': '64x256', 'tiled_grid': 112} | 44.8 | {'tiled_tile': '128x128', 'tiled_grid': 112} | 46.0 | 1.03x | yes |
| w4a16_tiled | layer=gate_up M=48 N=28672 K=4096 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 49.7 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 49.7 | 1.00x |  |
| w4a16_tiled | layer=gate_up M=64 N=28672 K=4096 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 55.8 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 55.8 | 1.00x |  |
| w4a16_tiled | layer=gate_up M=128 N=28672 K=4096 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 99.1 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 99.1 | 1.00x |  |
| w4a16_tiled | layer=gate_up M=256 N=28672 K=4096 | {'large': True, 'tiled_max_rows': 0, 'large_tile': '128x256', 'tiled_grid': 188} | 189.6 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 193.3 | 1.02x |  |
| w4a16_tiled | layer=gate_up M=512 N=28672 K=4096 | {'large': True, 'tiled_max_rows': 0, 'large_tile': '128x256', 'tiled_grid': 188} | 362.9 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 380.5 | 1.05x | yes |
| w4a16_tiled | layer=down M=1 N=4096 K=14336 | {'tiled_tile': '128x128', 'tiled_grid': 128} | 24.2 | {'tiled_tile': '128x128', 'tiled_grid': 128} | 24.2 | 1.00x |  |
| w4a16_tiled | layer=down M=16 N=4096 K=14336 | {'tiled_tile': '128x128', 'tiled_grid': 128} | 25.0 | {'tiled_tile': '128x128', 'tiled_grid': 128} | 25.0 | 1.00x |  |
| w4a16_tiled | layer=down M=32 N=4096 K=14336 | {'tiled_tile': '128x128', 'tiled_grid': 128} | 27.1 | {'tiled_tile': '128x128', 'tiled_grid': 128} | 27.1 | 1.00x |  |
| w4a16_tiled | layer=down M=48 N=4096 K=14336 | {'tiled_tile': '128x128', 'tiled_grid': 128} | 30.3 | {'tiled_tile': '128x128', 'tiled_grid': 128} | 30.3 | 1.00x |  |
| w4a16_tiled | layer=down M=64 N=4096 K=14336 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 37.3 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 37.3 | 1.00x |  |
| w4a16_tiled | layer=down M=128 N=4096 K=14336 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 56.0 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 56.0 | 1.00x |  |
| w4a16_tiled | layer=down M=256 N=4096 K=14336 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 99.3 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 99.3 | 1.00x |  |
| w4a16_tiled | layer=down M=512 N=4096 K=14336 | {'large': True, 'tiled_max_rows': 0, 'large_tile': '128x256', 'tiled_grid': 188} | 186.3 | {'tiled_tile': '64x128', 'tiled_grid': 188} | 191.8 | 1.03x | yes |
