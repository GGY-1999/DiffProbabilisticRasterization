# DiffProbabilisticRasterization

本包是 **Probabilistic Mesh Estimation（PME）** 的渲染后端。给定相机空间采样点、逐采样颜色、逐采样重要性权重和三角网格，它把每个几何样本以硬边方式光栅化，返回按概率加权的期望图像与深度，以及优化顶点分布所需的梯度。

代码同时托管在 [GitHub](https://github.com/GGY-1999/DiffProbabilisticRasterization) 和 [GitCode](https://gitcode.com/ggy__/DiffProbabilisticRasterization)。

[English](README.md) | **简体中文**

## 编译

依赖：带 CUDA 的 PyTorch、与之匹配的 CUDA Toolkit（提供 `nvcc`）以及 C++17 编译器。

```bash
pip install . --no-build-isolation
```

`--no-build-isolation` 会复用环境里已经装好的 PyTorch 和 CUDA Toolkit。编译会生成 `diff_prob_rasterize._C`。

## 接口

以下函数的输入均为 CUDA 张量。`B` 为批大小，`N` 为顶点数，`S` 为每个顶点的几何采样数，`T` 为三角面数，`H`/`W` 为图像高/宽。

### `ProbabilisticRasterize`

```python
from diff_prob_rasterize import ProbabilisticRasterize

img_render, depth, tri_pixel_sample, depth_mu0, img_mu0, tri_pixel_mu0 = \
    ProbabilisticRasterize.apply(
        points_sample1,           # (B, N, S, 3)  相机空间采样点
        prob_weight,              # (B, N, S)     逐采样重要性权重
        color_points,             # (B, N, S, 3)  逐采样颜色
        triangles,                # (T, 3)        int32 顶点索引
        fx, fy, cx, cy,           # 相机内参
        w, h,                     # 图像宽高
        bg_color,                 # (3,) 或 None  背景颜色
        debug,                    # bool
    )
```

| 返回值 | 形状 | 含义 |
| :-- | :-- | :-- |
| `img_render` | `(B, H, W, 3)` | 期望图像：对样本按概率加权平均 |
| `depth` | `(B, H, W)` | 期望深度 |
| `tri_pixel_sample` | `(B, H, W, S)` | 每个像素、每个样本对应的三角面索引（背景为 `-1`） |
| `depth_mu0` | `(B, H, W)` | 中心样本（索引 0）的深度 |
| `img_mu0` | `(B, H, W, 3)` | 中心样本的图像 |
| `tri_pixel_mu0` | `(B, H, W)` | 中心样本的三角面索引 |

中心样本（索引 0）单独渲染，并在加权平均前被移除；随机样本（索引 `1..S-1`）按 `prob_weight` 加权平均。

梯度语义：

- `points_sample1`、`triangles`、相机内参与 `w`/`h` 没有梯度。
- 回到顶点分布的唯一路径是 `prob_weight`；它的梯度返回给 PyTorch autograd，并由渲染器中的重要性权重公式继续链式传播。
- `color_points` 接收颜色梯度。
- `bg_color` 不为 `None` 时接收背景色梯度。

### `cal_tri_loss`

```python
tri_loss, tri_loss_max, tri_loss_min = cal_tri_loss(
    loss_img,          # (B, H, W)     逐像素损失
    tri_pixel_sample,  # (B, H, W, S)  每个像素、每个样本的三角面索引
    num_triangles,     # int
)
```

返回每个三角面的平均、最大和最小损失，形状均为 `(B, T)`。没有任何像素覆盖的三角面标记为 `-1`。

### `triangles_remove`

```python
mu0, sigma, color_coeffs_points, triangles = triangles_remove(
    mu0, sigma, color_coeffs_points, triangles,
    mask_stay,        # (T,) bool，True 表示保留该三角面
    init_sigma=None,  # 用于重置被删除三角面顶点的初始 sigma
)
```

删除 `mask_stay` 选中的三角面，移除不再被引用的顶点，重映射三角面索引，并把被删除三角面涉及顶点的 sigma 重置为 `init_sigma`。

### `triangles_add`

```python
mu0, triangles, color_coeffs_points, sigma = triangles_add(
    mu0, triangles, sigma, color_coeffs_points,
    mask_add,         # (T,) bool，True 表示细分该三角面
)
```

在边中点插入新顶点以细分选中的三角面。每个被选中的三角面分裂为四个三角面，共享被分裂边的相邻三角面也会被分裂，因此结果保持共形（无 T 形接缝）。新顶点的位置、sigma 和颜色由其两个父顶点取平均。

## 实现说明

- 前向：基于 16×16 像素瓦片的光栅化、边函数的内外判定，以及用于最近三角面的深度缓冲。
- 反向：一次遍历即可同时计算颜色梯度与概率权重梯度的融合 CUDA kernel。
- Python 封装会把输入转为连续内存，因此非连续张量也可传入。
- 前向要求每个顶点至少有一个样本（中心样本）。

## 许可证

MIT 许可证，见 [LICENSE](LICENSE)。版权所有 (c) 2026 Guangyan Guo。

## 引用

如果使用本包，请引用 PME 论文：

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
