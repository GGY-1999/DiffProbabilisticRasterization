# DiffProbabilisticRasterization

This package is the rendering backend of **Probabilistic Mesh Estimation (PME)**. Given camera-space sample points, per-sample colors, per-sample importance weights and a triangle mesh, it rasterizes every geometric sample with hard edges, and returns the probability-weighted average image and depth together with the gradients needed to optimize the vertex distributions.

Available on [GitHub](https://github.com/GGY-1999/DiffProbabilisticRasterization) and [GitCode](https://gitcode.com/ggy__/DiffProbabilisticRasterization).

**English** | [简体中文](README_zh.md)

## Build

Requirements: PyTorch with CUDA support, a matching CUDA toolkit (for `nvcc`), and a C++17 compiler.

```bash
pip install . --no-build-isolation
```

`--no-build-isolation` reuses the PyTorch and CUDA toolkit already installed in the environment. The build produces `diff_prob_rasterize._C`.

## API

All functions expect CUDA tensors with the shapes listed below. `B` is the batch size, `N` the number of vertices, `S` the number of geometric samples per vertex, `T` the number of triangles, and `H`/`W` the image size.

### `ProbabilisticRasterize`

```python
from diff_prob_rasterize import ProbabilisticRasterize

img_render, depth, tri_pixel_sample, depth_mu0, img_mu0, tri_pixel_mu0 = \
    ProbabilisticRasterize.apply(
        points_sample1,           # (B, N, S, 3)  camera-space sample points
        prob_weight,              # (B, N, S)     per-sample importance weights
        color_points,             # (B, N, S, 3)  per-sample colors
        triangles,                # (T, 3)        int32 vertex indices
        fx, fy, cx, cy,           # camera intrinsics
        w, h,                     # image width and height
        bg_color,                 # (3,) or None  background color
        debug,                    # bool
    )
```

| Return | Shape | Meaning |
| :-- | :-- | :-- |
| `img_render` | `(B, H, W, 3)` | Expected image: probability-weighted average over the samples |
| `depth` | `(B, H, W)` | Expected depth |
| `tri_pixel_sample` | `(B, H, W, S)` | Triangle index per pixel and sample (`-1` for background) |
| `depth_mu0` | `(B, H, W)` | Depth of the center sample (index 0) |
| `img_mu0` | `(B, H, W, 3)` | Image of the center sample |
| `tri_pixel_mu0` | `(B, H, W)` | Triangle index of the center sample |

The center sample (index 0) is rendered separately and removed before the weighted average; the random samples (indices `1..S-1`) are averaged with `prob_weight`.

Gradient semantics:

- `points_sample1`, `triangles`, the intrinsics and `w`/`h` receive no gradient.
- The only path back to the vertex distributions is `prob_weight`; its gradient is returned to PyTorch autograd and chained through the importance-weight formula in the renderer.
- `color_points` receives the color gradient.
- `bg_color` receives a gradient when it is not `None`.

### `cal_tri_loss`

```python
tri_loss, tri_loss_max, tri_loss_min = cal_tri_loss(
    loss_img,          # (B, H, W)     per-pixel loss
    tri_pixel_sample,  # (B, H, W, S)  triangle index per pixel and sample
    num_triangles,     # int
)
```

Returns the mean, maximum and minimum loss per triangle, each of shape `(B, T)`. Triangles without any covered pixel are marked with `-1`.

### `triangles_remove`

```python
mu0, sigma, color_coeffs_points, triangles = triangles_remove(
    mu0, sigma, color_coeffs_points, triangles,
    mask_stay,        # (T,) bool, True keeps the triangle
    init_sigma=None,  # initial sigma used to reset vertices of removed triangles
)
```

Removes the triangles selected by `mask_stay`, drops the vertices that are no longer referenced, remaps the triangle indices, and resets the sigma of vertices touched by removed triangles to `init_sigma`.

### `triangles_add`

```python
mu0, triangles, color_coeffs_points, sigma = triangles_add(
    mu0, triangles, sigma, color_coeffs_points,
    mask_add,         # (T,) bool, True subdivides the triangle
)
```

Subdivides the selected triangles by inserting vertices at edge midpoints. Each selected triangle becomes four triangles, and neighboring triangles that share a split edge are split as well, so the result stays conforming (no T-junctions). New vertices average the position, sigma and color of their two parent vertices.

## Implementation notes

- Forward pass: tile-based rasterization over 16×16 pixel tiles, edge-function point-in-triangle tests, and a Z-buffer for the nearest triangle.
- Backward pass: fused CUDA kernels compute the color and probability-weight gradients in one sweep.
- Inputs are made contiguous by the Python wrapper; non-contiguous tensors are accepted.
- The forward pass requires at least one sample per vertex (the center sample).

## License

MIT License. See [LICENSE](LICENSE). Copyright (c) 2026 Guangyan Guo.

## Citation

If you use this package, please cite the PME paper:

```bibtex
@misc{guo2026pme,
  title        = {Probabilistic Mesh Estimation},
  author       = {Guo, Guangyan and Cheng, Jianhua and Zhao, Guojing and
                  Bai, RunZe and Liu, Zhonghua and Zhu, Guanzhen},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24372069},
  url          = {https://doi.org/10.5281/zenodo.24372069}
}
```
