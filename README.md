> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is a **research prototype and proof-of-concept demonstrating GPU/CUDA speedup potential**. It has **not** been formally validated for clinical, diagnostic, operational, or production scientific use — please **do not** use it as a sole source of truth or for medical, clinical, or mission-critical decisions.
>
> I'd love to explore **independent validation, edge-case testing, and comparisons against reference CPU pipelines** — if you're a domain expert or researcher interested in verifying or extending these results, please open an issue or PR!

# nlloc-gpu

**Zero-dependency CUDA C++17 3D Probabilistic Equal-Differential-Time (EDT) Earthquake Hypocenter Locator (inspired by Anthony Lomax's `NonLinLoc`, GPL-3.0).**

## Why This Exists

Modern GPU deep-learning seismic phase pickers (`PhaseNet`, `EQTransformer`, `SeisBench`) detect 100× more micro-earthquakes during swarms and aftershock sequences — and then observatory pipelines stall on CPU-only 3D probabilistic earthquake location (`NonLinLoc`).

`nlloc-gpu` evaluates the exact **Lomax (2005) Equal-Differential-Time (EDT)** outlier-resistant 3D posterior PDF across full 3D crustal volumes (`64 × 64 × 32 = 131,072` voxels) for batches of earthquakes simultaneously on GPU (zero external dependencies, 0 compiler warnings):
- **1 CUDA Block (`256` threads) per earthquake:** Exhaustive 3D global grid search for exact ML hypocenter + sub-voxel $15 \times 15 \times 15$ posterior-moment integration for posterior mean $(x, y, z)$, 68% error ellipsoid $(\sigma_x, \sigma_y, \sigma_z)$, and median origin time $t_0$.
- **Exact EDT Outlier Immunity:** Eliminates origin time $t_0$ analytically across all station pairs $(a, b)$ so even **20% wildly corrupted AI phase picks** don't pull the hypocenter off the fault.

## Real USGS 2019 Ridgecrest M7.1 California Earthquake Sequence Benchmark

Evaluated on **476 real earthquakes** fetched live from `earthquake.usgs.gov` (`July 4–12, 2019`, M 2.4–4.5) over `131,072` 3D crustal voxels (`62.39 Million` EDT evaluations) on an RTX 2070 vs. compiled C++17 `-O3` CPU oracle:

| Regime | `nlloc-gpu` (RTX 2070) | Throughput | CPU 1T (`-O3`) | CPU 8T OpenMP | CPU Oracle Parity | Median Error vs. USGS (Horiz / Depth) |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| **Clean Picks (20 P+S/quake)** | **0.1487 s** | **3,201 quakes/s** (`420M` vox/s) | `269.91 s` (**1,815×**) | `53.64 s` (**361×**) | **`4.29e-06 km` (`4.3 mm`!)** | **`0.176 km` / `0.279 km`** |
| **20% Corrupted AI Picks (`±2.5–5.0 s`!)** | **0.1333 s** | **3,571 quakes/s** (`468M` vox/s) | `274.27 s` (**2,058×**) | `42.21 s` (**317×**) | **`4.77e-06 km` (`4.8 mm`!)** | **`0.191 km` / `0.336 km`** |

## Build & Run
```bash
make ARCH=sm_75
python3 run_nlloc_ridgecrest.py
```

## License
GNU General Public License v3.0 (GPL-3.0) — aligned with `alomax/NonLinLoc`.

## Interactive 3D Browser Map
Open [`ridgecrest_3d_quake_map.html`](ridgecrest_3d_quake_map.html) offline in any browser (zero external dependencies) to scrub through the July 2019 Ridgecrest M6.4 → M7.1 earthquake swarm in 3D, toggle **Clean vs. 20% Corrupted AI Picks vs. USGS**, and inspect 68% EDT error ellipses.
