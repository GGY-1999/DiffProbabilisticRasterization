"""
@file __init__.py
@brief 概率光栅化 Python 接口 / Probabilistic Rasterization Python Interface

功能概述 / Overview:
  提供概率光栅化的 Python 层封装，包括：
  - ProbabilisticRasterize: 可微光栅化 autograd 函数（前向 + 反向传播）
  - cal_tri_loss: 三角面误差计算
  - triangles_remove: 三角面删除
  - triangles_add: 三角面细分添加

  Provides Python layer wrappers for probabilistic rasterization, including:
  - ProbabilisticRasterize: Differentiable rasterization autograd function (forward + backward)
  - cal_tri_loss: Triangle loss computation
  - triangles_remove: Triangle removal
  - triangles_add: Triangle subdivision addition

调用关系 / Call Chain:
  用户代码 (train.py)
    -> ProbabilisticRasterize.apply()
      -> _C.probabilistic_rasterize_cuda() [C++ Extension]
        -> RasterizeKernels.cu [CUDA Kernels]
"""

import math
from typing import NamedTuple
import torch.nn as nn
import torch
import torch.nn.functional as F
import numpy as np
from . import _C


# ============================================================
# 全局常量 / Global Constants
# ============================================================

EPSILON = 1e-5


# ============================================================
# 可微光栅化函数 / Differentiable Rasterization Function
# ============================================================

class ProbabilisticRasterize(torch.autograd.Function):
    """
    @brief 概率光栅化 autograd 函数 / Probabilistic Rasterization autograd Function

    前向传播流程 / Forward Pipeline:
      Phase 1: 数据准备 -> 校验输入并构造 sigma 修正量与协方差矩阵
               Data Preparation -> Validate inputs, build modified sigma and covariance
      Phase 2: CUDA 光栅化 -> 调用 C++ Extension 执行光栅化
               CUDA Rasterization -> Call C++ Extension for rasterization
      Phase 3: 中心点提取 -> 提取中心点采样结果并合成背景色
               Center Point Extraction -> Extract center-sample results and composite background
      Phase 4: 去除中心点采样 -> 从采样数组中移除索引 0
               Remove Center Sample -> Drop index 0 from sample arrays
      Phase 5: 概率加权求和 -> 按概率权重加权平均生成图像与深度图
               Probabilistic Weighted Sum -> Weighted average for final image and depth map

    反向传播流程 / Backward Pipeline:
      Phase 1: 数据恢复 -> 从 ctx 恢复前向传播保存的变量
               Data Recovery -> Restore forward pass variables from ctx
      Phase 2: 背景色梯度 -> 计算背景色梯度
               Background Color Gradient -> Compute background color gradient
      Phase 3: 梯度归一化 -> 对输入梯度进行概率权重归一化
               Gradient Normalization -> Normalize input gradients by probabilistic weights
      Phase 4: 概率权重梯度计算 -> 通过链式法则计算概率权重的中间梯度
               Probabilistic Weight Gradient Computation -> Compute intermediate gradient via chain rule
      Phase 5: CUDA 反向传播 -> 调用融合 kernel 计算颜色和权重梯度
               CUDA Backward Pass -> Call fused kernel for color and weight gradients

    说明 / Notes:
      采样点生成、坐标变换、逐采样色彩计算和重要性权重计算已移至主项目渲染器中完成，
      此 autograd 函数专注于 CUDA 光栅化和梯度聚合。
      grad_prob_weight 会返回给 PyTorch autograd 引擎，自动链接到 renderer 中的
      prob_weight 公式，从而将梯度传播到 mu0 和 sigma。
      Sample generation, coordinate transform, per-sample color computation and
      importance weight calculation are now done in the main project renderer.
      This autograd function focuses on CUDA rasterization and gradient aggregation.
      grad_prob_weight is returned to PyTorch autograd, which chains through
      the prob_weight formula in the renderer to compute mu0 and sigma gradients.
    """

    @staticmethod
    def forward(
        ctx,
        points_sample1: torch.Tensor,             # 相机空间采样点 (B, N, S, 3) / Camera-space sample points
        prob_weight_points_sample: torch.Tensor,  # 重要性权重 (B, N, S) / Importance weights (B, N, S)
        color_points: torch.Tensor,               # 逐采样颜色 (B, N, S, 3) / Per-sample colors (B, N, S, 3)
        triangles: torch.Tensor,                  # 三角形顶点索引 (T, 3) / Triangle vertex indices (T, 3)
        fx: float, fy: float, cx: float, cy: float,  # 相机内参 / Camera intrinsics
        w: int, h: int,                           # 图像宽高 / Image width and height
        bg_color: torch.Tensor = None,            # 背景颜色 / Background color
        debug: bool = False,                      # 调试标志 / Debug flag
    ):
        # ============================================================
        # Phase 1: 数据准备 / Data Preparation
        # ============================================================

        device = points_sample1.device
        batch_size = points_sample1.shape[0]
        num_points = points_sample1.shape[1]
        num_sample_total = points_sample1.shape[2]
        num_triangles = triangles.shape[0]

        # --- 采样数量检查：至少 1 个采样(中心采样) / Sample Count Check: at least 1 sample (center sample) ---
        assert(num_sample_total >= 1), \
            f"num_sample_total must be >= 1 (at least the center sample), got {num_sample_total}"

        # --- mu1 = 中心点采样 (索引 0) / mu1 = center sample (index 0) ---
        mu1 = points_sample1[:, :, 0, :]  # (B, N, 3)

        # --- 输入形状检查 / Input Shape Validation ---
        assert(points_sample1.shape == (batch_size, num_points, num_sample_total, 3))
        assert(mu1.shape == (batch_size, num_points, 3))
        assert(prob_weight_points_sample.shape == (batch_size, num_points, num_sample_total))
        assert(color_points.shape == (batch_size, num_points, num_sample_total, 3))
        assert(triangles.shape == (num_triangles, 3))

        # ============================================================
        # Phase 2: CUDA 光栅化 / CUDA Rasterization
        # ============================================================

        # --- 确保内存连续 / Ensure Memory Contiguity ---
        points_sample1_c = points_sample1.contiguous()
        mu1_c = mu1.contiguous()
        color_points_c = color_points.contiguous()
        triangles_c = triangles.contiguous()
        prob_weight_points_sample_c = prob_weight_points_sample.contiguous()

        img_sample, depth_sample, tri_pixel_sample, img_weight_sample, \
            img_prob_weight_sample, img_relative, img_relative_be = _C.probabilistic_rasterize_cuda(
                points_sample1_c,
                mu1_c,
                color_points_c,
                triangles_c,
                prob_weight_points_sample_c,
                fx, fy, cx, cy, w, h,
                batch_size,
                num_points,
                num_triangles,
                num_sample_total
            )

        # --- NaN诊断: CUDA输入 / NaN Diagnostic: CUDA Inputs ---
        input_nan = []
        if torch.isnan(points_sample1_c).any():
            input_nan.append(f"points_sample1({torch.isnan(points_sample1_c).sum().item()})")
        if torch.isnan(color_points_c).any():
            input_nan.append(f"color_points({torch.isnan(color_points_c).sum().item()})")
        if torch.isnan(prob_weight_points_sample_c).any():
            input_nan.append(f"prob_weight({torch.isnan(prob_weight_points_sample_c).sum().item()})")
        if input_nan:
            print(f"\n[NAN CUDA INPUT] inputs with NaN: {', '.join(input_nan)}")

        # --- 输出形状检查 / Output Shape Validation ---
        assert(img_sample.shape == (batch_size, h, w, num_sample_total, 3))
        assert(depth_sample.shape == (batch_size, h, w, num_sample_total))
        assert(tri_pixel_sample.shape == (batch_size, h, w, num_sample_total))
        assert(img_weight_sample.shape == (batch_size, h, w, num_sample_total, 3))
        assert(img_prob_weight_sample.shape == (batch_size, h, w, num_sample_total))

        # --- NaN诊断: CUDA光栅化输出 / NaN Diagnostic: CUDA Rasterization Outputs ---
        nan_flags = []
        if torch.isnan(img_sample).any():
            nan_flags.append(f"img_sample({torch.isnan(img_sample).sum().item()})")
        if torch.isnan(depth_sample).any():
            nan_flags.append(f"depth_sample({torch.isnan(depth_sample).sum().item()})")
        if torch.isnan(img_weight_sample).any():
            nan_flags.append(f"img_weight_sample({torch.isnan(img_weight_sample).sum().item()})")
        if torch.isnan(img_prob_weight_sample).any():
            nan_flags.append(f"img_prob_weight_sample({torch.isnan(img_prob_weight_sample).sum().item()})")
        if nan_flags:
            print(f"\n[NAN CUDA RASTER] outputs with NaN: {', '.join(nan_flags)}")
            print(f"  img_sample range: [{img_sample.min().item():.6f}, {img_sample.max().item():.6f}]")
            print(f"  depth_sample range: [{depth_sample.min().item():.6f}, {depth_sample.max().item():.6f}]")
            print(f"  img_prob_weight_sample range: [{img_prob_weight_sample.min().item():.6f}, {img_prob_weight_sample.max().item():.6f}]")

        # ============================================================
        # Phase 3: 中心点提取 / Center Point Extraction
        # ============================================================

        depth_mu0 = depth_sample[:, :, :, 0]
        img_mu0 = img_sample[:, :, :, 0, :]
        tri_pixel_mu0 = tri_pixel_sample[:, :, :, 0:1]

        # --- 中心点背景色合成 / Center Point Background Color Compositing ---
        if bg_color is not None:
            no_hit_mu0 = (tri_pixel_mu0 == -1).float()
            img_mu0 = torch.where(no_hit_mu0[:, :, :, :, None] > 0.5,
                                  bg_color[:, :, :, None, :],
                                  img_mu0[:, :, :, None, :])[:, :, :, 0, :]

        # ============================================================
        # Phase 4: 去除中心点采样 / Remove Center Sample
        # ============================================================

        num_sample = num_sample_total - 1
        if num_sample > 0:
            img_sample = img_sample[:, :, :, 1:, :]
            depth_sample = depth_sample[:, :, :, 1:]
            img_weight_sample = img_weight_sample[:, :, :, 1:, :]
            img_prob_weight_sample = img_prob_weight_sample[:, :, :, 1:]
            prob_weight_points_sample = prob_weight_points_sample[:, :, 1:]
            tri_pixel_sample = tri_pixel_sample[:, :, :, 1:]

        # ============================================================
        # Phase 5: 概率加权求和 / Probabilistic Weighted Sum
        # ============================================================

        img_prob_weight_sum = torch.sum(img_prob_weight_sample, dim=-1)

        # --- 背景色合成 / Background Color Compositing ---
        if bg_color is not None:
            no_hit = (tri_pixel_sample == -1).float()
            bg_expanded = bg_color[:, :, :, None, :]
            img_sample = torch.where(no_hit[:, :, :, :, None] > 0.5, bg_expanded, img_sample)
        ctx.bg_color_used = (bg_color is not None)

        # --- 生成最终渲染结果 / Generate Final Rendered Results ---
        img_render = torch.sum(img_sample * img_prob_weight_sample[:, :, :, :, None], dim=-2) \
                     / (img_prob_weight_sum[:, :, :, None] + 1e-6)

        depth = torch.sum(depth_sample * img_prob_weight_sample, dim=-1) \
                / (img_prob_weight_sum + 1e-6)

        # --- 保存反向传播所需变量 / Save Variables for Backward Pass ---
        ctx.save_for_backward(
            triangles,
            img_sample,
            depth_sample,
            img_weight_sample,
            img_prob_weight_sample,
            prob_weight_points_sample,
            img_prob_weight_sum,
            tri_pixel_sample,
            img_relative,
            img_relative_be,
            img_render,
            depth
        )

        return img_render, depth, tri_pixel_sample, depth_mu0, img_mu0, tri_pixel_mu0

    @staticmethod
    def backward(ctx, grad_img_render, grad_depth, grad_tri_pixel_sample,
                 grad_depth_mu0, grad_img_mu0, grad_tri_pixel_mu0):
        """
        @brief 反向传播 / Backward Pass

        返回 grad_prob_weight 让 PyTorch autograd 自动链接到 mu0/sigma 梯度。
        Returns grad_prob_weight for PyTorch autograd to chain to mu0/sigma gradients.
        """

        # ============================================================
        # Phase 1: 数据恢复 / Data Recovery
        # ============================================================

        (
            triangles,
            img_sample,
            depth_sample,
            img_weight_sample,
            img_prob_weight_sample,
            prob_weight_points_sample,
            img_prob_weight_sum,
            tri_pixel_sample,
            img_relative,
            img_relative_be,
            img_render,
            depth
        ) = ctx.saved_tensors

        device = triangles.device

        num_triangles = triangles.shape[0]
        num_sample = prob_weight_points_sample.shape[-1]
        batch_size = img_sample.shape[0]
        h = img_sample.shape[1]
        w = img_sample.shape[2]
        num_points = prob_weight_points_sample.shape[1]
        num_relative_max = img_relative.shape[-1]

        # ============================================================
        # Phase 2: 背景色梯度 / Background Color Gradient
        # ============================================================

        grad_bg_color = None
        if ctx.bg_color_used:
            no_hit_bw = (tri_pixel_sample == -1).float()
            bg_weight_sum = torch.sum(no_hit_bw * img_prob_weight_sample, dim=-1)
            grad_bg_color = grad_img_render * bg_weight_sum[:, :, :, None] \
                            / (img_prob_weight_sum[:, :, :, None] + 1e-6)

        # ============================================================
        # Phase 3: 梯度归一化 / Gradient Normalization
        # ============================================================

        grad_img_render = grad_img_render / (img_prob_weight_sum[:, :, :, None] + 1e-6)
        grad_depth = grad_depth / (img_prob_weight_sum + 1e-6)

        # --- 形状检查 / Shape Validation ---
        assert(grad_img_render.shape == (batch_size, h, w, 3))
        assert(grad_depth.shape == (batch_size, h, w))
        assert(img_sample.shape == (batch_size, h, w, num_sample, 3))
        assert(depth_sample.shape == (batch_size, h, w, num_sample))
        assert(tri_pixel_sample.shape == (batch_size, h, w, num_sample))
        assert(prob_weight_points_sample.shape == (batch_size, num_points, num_sample))
        assert(img_weight_sample.shape == (batch_size, h, w, num_sample, 3))
        assert(img_prob_weight_sample.shape == (batch_size, h, w, num_sample))
        assert(img_relative.shape == (batch_size, num_relative_max))
        assert(img_relative_be.shape == (batch_size, h, w, 2))

        # ============================================================
        # Phase 4: 概率权重梯度计算 / Probabilistic Weight Gradient Computation
        # ============================================================

        grad_img_prob_weight_sample = torch.sum(
            grad_img_render[:, :, :, None, :] * (img_sample - img_render[:, :, :, None, :]), dim=-1) \
            + grad_depth[:, :, :, None] * (depth_sample - depth[:, :, :, None])
        grad_img_prob_weight_sample = grad_img_prob_weight_sample.reshape(batch_size, h * w, num_sample)

        # ============================================================
        # Phase 5: CUDA 反向传播 / CUDA Backward Pass
        # ============================================================

        tri_pixel_sample = tri_pixel_sample.contiguous()
        triangles = triangles.contiguous()
        grad_img_render = grad_img_render.contiguous()
        img_prob_weight_sample = img_prob_weight_sample.contiguous()
        img_weight_sample = img_weight_sample.contiguous()
        img_relative = img_relative.contiguous()
        img_relative_be = img_relative_be.contiguous()
        grad_img_prob_weight_sample = grad_img_prob_weight_sample.contiguous()
        prob_weight_points_sample = prob_weight_points_sample.contiguous()

        grad_prob_weight_points_sample, grad_color_points_sample = _C.probabilistic_rasterize_backward_cuda(
            tri_pixel_sample,
            triangles,
            grad_img_render,
            img_prob_weight_sample,
            img_weight_sample,
            img_relative,
            img_relative_be,
            grad_img_prob_weight_sample,
            prob_weight_points_sample,
            batch_size,
            num_points,
            num_triangles,
            num_sample,
            num_relative_max,
            w,
            h
        )

        assert(grad_prob_weight_points_sample.shape == (batch_size, num_points, num_sample))
        assert(grad_color_points_sample.shape == (batch_size, num_points, num_sample, 3))

        # --- Pad prob_weight gradient to full shape (B,N,S) / 将概率权重梯度补回完整形状 ---
        # Forward Phase 4 removed center sample (index 0), but PyTorch autograd expects
        # gradient shape to match the original forward input shape (B, N, num_sample_total).
        # Insert zero gradient for the center sample at position 0.
        # Forward Phase 4 去掉了中心采样 (index 0)，但 PyTorch autograd 要求梯度形状匹配
        # 原始 forward 输入形状 (B, N, num_sample_total)。在位置 0 插入中心采样的零梯度。
        num_sample_total = num_sample + 1
        grad_prob_weight_points_sample = torch.cat([
            torch.zeros(batch_size, num_points, 1, device=device, dtype=grad_prob_weight_points_sample.dtype),
            grad_prob_weight_points_sample
        ], dim=-1)
        assert(grad_prob_weight_points_sample.shape == (batch_size, num_points, num_sample_total))

        # --- Pad color gradient to full shape (B,N,S,3) / 将颜色梯度补回完整形状 ---
        # Same as prob_weight: forward stripped center sample, so pad with zero at index 0.
        # 与 prob_weight 同理：forward 去掉了中心采样，所以在 index 0 补零。
        grad_color_points_sample = torch.cat([
            torch.zeros(batch_size, num_points, 1, 3, device=device, dtype=grad_color_points_sample.dtype),
            grad_color_points_sample
        ], dim=-2)
        assert(grad_color_points_sample.shape == (batch_size, num_points, num_sample_total, 3))

        # ============================================================
        # 返回梯度 / Return Gradients
        # forward inputs: points_sample1, prob_weight, color_points, triangles,
        #                 fx, fy, cx, cy, w, h, bg_color, debug
        # grad_prob_weight 继续向 prob_weight→mu0/sigma 的链式传播
        # ============================================================
        return (
            None,                              # points_sample1 (无梯度)
            grad_prob_weight_points_sample,     # prob_weight 梯度 → 继续传播到 mu0, sigma
            grad_color_points_sample,           # 颜色梯度 (B, N, S, 3)
            None,                              # triangles (离散，无梯度)
            None, None, None, None,            # fx, fy, cx, cy (无梯度)
            None, None,                        # w, h (无梯度)
            grad_bg_color,                     # 背景色梯度
            None,                              # debug (无梯度)
        )


# ============================================================
# 三角面误差计算 / Triangle Loss Computation
# ============================================================

def cal_tri_loss(
    loss_img: torch.Tensor,             # 像素误差图 (B, H, W) / Per-pixel loss map
    tri_pixel_sample: torch.Tensor,     # 像素三角形索引 (B, H, W, S) / Per-pixel triangle index
    num_triangles: int                  # 三角形数量 / Number of triangles
):
    """
    @brief 计算每个三角面的平均误差、最大误差和最小误差
           Compute average, maximum, and minimum loss per triangle

    计算流程 / Computation Pipeline:
      Phase 1: 数据展开 -> 将像素误差按三角形索引展开为一维数组
               Data Flattening -> Flatten pixel losses by triangle index to 1D array
      Phase 2: 排序分组 -> 按三角形索引排序，使同一三角形的像素相邻
               Sort & Group -> Sort by triangle index, making pixels of same triangle adjacent
      Phase 3: CUDA 误差统计 -> 调用 kernel 计算平均/最大/最小误差
               CUDA Loss Statistics -> Call kernel to compute average/max/min loss
      Phase 4: 结果聚合 -> 对有效像素求平均，处理无像素三角形
               Result Aggregation -> Average over valid pixels, handle triangles with no pixels
    """

    height = loss_img.shape[1]
    width = loss_img.shape[2]
    num_sample = tri_pixel_sample.shape[-1]
    batch_size = tri_pixel_sample.shape[0]

    # ============================================================
    # Phase 1: 数据展开 / Data Flattening
    # ============================================================

    loss_img_line = loss_img[:, :, :, None].repeat(1, 1, 1, num_sample) \
                    .reshape(batch_size, height * width, num_sample)
    tri_pixel_sample_line = tri_pixel_sample.reshape(batch_size, height * width, num_sample)

    # ============================================================
    # Phase 2: 排序分组 / Sort & Group
    # 功能：按三角形索引排序，使同一三角形的像素相邻
    # Purpose: Sort by triangle index, making pixels of same triangle adjacent
    # ============================================================

    tri_pixel_sample_sorted, tri_pixel_sample_sorted_index = torch.sort(tri_pixel_sample_line, dim=1)
    loss_img_sorted = torch.gather(loss_img_line, dim=1, index=tri_pixel_sample_sorted_index)

    assert(tri_pixel_sample_sorted.shape == (batch_size, height * width, num_sample))
    assert(loss_img_sorted.shape == (batch_size, height * width, num_sample))

    # ============================================================
    # Phase 3: CUDA 误差统计 / CUDA Loss Statistics
    # ============================================================

    tri_loss, tri_loss_max, tri_loss_min = _C.cal_tri_loss_cuda(
        loss_img_sorted,
        tri_pixel_sample_sorted,
        batch_size,
        num_triangles,
        num_sample,
        width,
        height
    )

    # ============================================================
    # Phase 4: 结果聚合 / Result Aggregation
    # 功能：对有效像素求平均，处理无像素三角形
    # Purpose: Average over valid pixels, handle triangles with no pixels
    # ============================================================

    tri_sample_num = torch.sum(tri_loss_max[:, :, :] >= 0, dim=-1)  # (B, T)

    tri_loss_return = torch.sum(tri_loss * (tri_loss >= 0), dim=-1) / (tri_sample_num + 1e-6)
    tri_loss_max_return = torch.sum(tri_loss_max * (tri_loss_max >= 0), dim=-1) / (tri_sample_num + 1e-6)
    tri_loss_min_return = torch.sum(tri_loss_min * (tri_loss_min >= 0), dim=-1) / (tri_sample_num + 1e-6)

    # --- 无像素三角形标记为 -1 / Mark Triangles with No Pixels as -1 ---
    tri_loss_return[tri_sample_num < 0.5] = -1
    tri_loss_max_return[tri_sample_num < 0.5] = -1
    tri_loss_min_return[tri_sample_num < 0.5] = -1

    return tri_loss_return, tri_loss_max_return, tri_loss_min_return


# ============================================================
# 三角面删除 / Triangle Removal
# ============================================================

def triangles_remove(
    mu0: torch.Tensor,                  # 点中心位置 (N, 3) / Point center positions
    sigma: torch.Tensor,                # 点尺度参数 (N,) / Point scale parameters
    color_coeffs_points: torch.Tensor,  # 点颜色系数 (N, C) / Point color coefficients
    triangles: torch.Tensor,            # 三角形顶点索引 (T, 3) / Triangle vertex indices
    mask_stay: torch.Tensor,            # 保留掩码 (T,) bool / Retention mask
    init_sigma: float = None            # 初始化 sigma 值 / Initial sigma value（非 PMR 渲染器可为 None）
):
    """
    @brief 删除指定三角面，重置被删除三角面顶点的 sigma 值
           Remove specified triangles, reset sigma of removed triangle vertices

    操作流程 / Operation Pipeline:
      Phase 1: 识别删除顶点 -> 找出被删除三角面涉及的所有顶点
               Identify Removed Vertices -> Find all vertices involved in removed triangles
      Phase 2: 重置 sigma -> 将被删除顶点的 sigma 重置为初始值
               Reset Sigma -> Reset sigma of removed vertices to initial value
      Phase 3: 过滤数据 -> 保留未被删除的三角面和顶点
               Filter Data -> Keep non-removed triangles and vertices
      Phase 4: 索引重映射 -> 重新映射三角面顶点索引到新顶点数组
               Index Remapping -> Remap triangle vertex indices to new vertex array
    """

    # ============================================================
    # Phase 1: 识别删除顶点 / Identify Removed Vertices
    # ============================================================

    idx_points_remove = torch.unique(triangles[~mask_stay, :].reshape(-1))
    idx_points_stay = torch.unique(triangles[mask_stay, :].reshape(-1))
    has_sigma = sigma is not None

    # ============================================================
    # Phase 2: 重置 sigma / Reset Sigma
    # ============================================================

    if has_sigma:
        sigma = sigma.detach()
        sigma[idx_points_remove] = init_sigma

    # ============================================================
    # Phase 3: 过滤数据 / Filter Data
    # ============================================================

    triangles = triangles[mask_stay, :]

    mu0_old_count = mu0.shape[0]
    mu0 = mu0.detach()[idx_points_stay, :]
    sigma = sigma.detach()[idx_points_stay] if has_sigma else None
    color_coeffs_points = color_coeffs_points.detach()[idx_points_stay, :]

    # ============================================================
    # Phase 4: 索引重映射 / Index Remapping
    # 功能：将旧顶点索引映射到新顶点数组的连续索引
    # Purpose: Map old vertex indices to contiguous indices in new vertex array
    # ============================================================

    old_to_new = torch.full((mu0_old_count,), -1, dtype=torch.int32, device=triangles.device)
    old_to_new[idx_points_stay] = torch.arange(len(idx_points_stay), dtype=torch.int32, device=triangles.device)
    triangles = old_to_new[triangles]

    return mu0, sigma, color_coeffs_points, triangles


# ============================================================
# 三角面细分添加 / Triangle Subdivision Addition
# ============================================================

def _compute_edge_keys(tris):
    """
    @brief 计算三角面的边编码键 / Compute edge encoded keys for triangles

    功能：将每条边编码为 (min_vertex << 32) | max_vertex，用于边的唯一标识和快速查找
    Purpose: Encode each edge as (min_vertex << 32) | max_vertex for unique identification and fast lookup
    """
    v0 = tris[:, 0].to(torch.int64)
    v1 = tris[:, 1].to(torch.int64)
    v2 = tris[:, 2].to(torch.int64)

    e01_min = torch.min(v0, v1); e01_max = torch.max(v0, v1)
    e12_min = torch.min(v1, v2); e12_max = torch.max(v1, v2)
    e20_min = torch.min(v2, v0); e20_max = torch.max(v2, v0)

    return torch.stack([
        (e01_min << 32) | e01_max,
        (e12_min << 32) | e12_max,
        (e20_min << 32) | e20_max,
    ], dim=1)


def _split_addition_triangles(a, b, c, m_ab, m_bc, m_ca):
    """
    @brief 根据共边中点分裂三角面 / Split triangles based on shared edge midpoints

    分裂策略 / Split Strategy:
      - 1 条共边: 分裂为 2 个三角面
        1 shared edge: Split into 2 triangles
      - 2 条共边: 分裂为 3 个三角面
        2 shared edges: Split into 3 triangles
      - 3 条共边: 分裂为 4 个三角面
        3 shared edges: Split into 4 triangles
    """
    has_ab = m_ab != -1
    has_bc = m_bc != -1
    has_ca = m_ca != -1
    num_mid = has_ab.int() + has_bc.int() + has_ca.int()

    result_parts = []

    # --- 1 条共边: AB 边 / 1 Shared Edge: AB ---
    mask = (num_mid == 1) & has_ab
    if mask.any():
        result_parts.append(torch.stack([
            torch.stack([c[mask], a[mask], m_ab[mask]], dim=1),
            torch.stack([m_ab[mask], b[mask], c[mask]], dim=1),
        ], dim=1).reshape(-1, 3))

    # --- 1 条共边: BC 边 / 1 Shared Edge: BC ---
    mask = (num_mid == 1) & has_bc
    if mask.any():
        result_parts.append(torch.stack([
            torch.stack([a[mask], b[mask], m_bc[mask]], dim=1),
            torch.stack([m_bc[mask], c[mask], a[mask]], dim=1),
        ], dim=1).reshape(-1, 3))

    # --- 1 条共边: CA 边 / 1 Shared Edge: CA ---
    mask = (num_mid == 1) & has_ca
    if mask.any():
        result_parts.append(torch.stack([
            torch.stack([b[mask], c[mask], m_ca[mask]], dim=1),
            torch.stack([m_ca[mask], a[mask], b[mask]], dim=1),
        ], dim=1).reshape(-1, 3))

    # --- 2 条共边: 无 AB 边 / 2 Shared Edges: No AB ---
    mask = (num_mid == 2) & ~has_ab
    if mask.any():
        result_parts.append(torch.stack([
            torch.stack([a[mask], b[mask], m_ca[mask]], dim=1),
            torch.stack([m_ca[mask], b[mask], m_bc[mask]], dim=1),
            torch.stack([m_ca[mask], c[mask], m_bc[mask]], dim=1),
        ], dim=1).reshape(-1, 3))

    # --- 2 条共边: 无 BC 边 / 2 Shared Edges: No BC ---
    mask = (num_mid == 2) & ~has_bc
    if mask.any():
        result_parts.append(torch.stack([
            torch.stack([a[mask], m_ab[mask], m_ca[mask]], dim=1),
            torch.stack([m_ca[mask], b[mask], m_ab[mask]], dim=1),
            torch.stack([m_ca[mask], c[mask], b[mask]], dim=1),
        ], dim=1).reshape(-1, 3))

    # --- 2 条共边: 无 CA 边 / 2 Shared Edges: No CA ---
    mask = (num_mid == 2) & ~has_ca
    if mask.any():
        result_parts.append(torch.stack([
            torch.stack([a[mask], m_ab[mask], m_bc[mask]], dim=1),
            torch.stack([m_ab[mask], b[mask], m_bc[mask]], dim=1),
            torch.stack([m_bc[mask], c[mask], a[mask]], dim=1),
        ], dim=1).reshape(-1, 3))

    # --- 3 条共边: 全部 / 3 Shared Edges: All ---
    mask = num_mid == 3
    if mask.any():
        result_parts.append(torch.stack([
            torch.stack([a[mask], m_ab[mask], m_ca[mask]], dim=1),
            torch.stack([m_ab[mask], b[mask], m_bc[mask]], dim=1),
            torch.stack([m_ca[mask], m_bc[mask], c[mask]], dim=1),
            torch.stack([m_ab[mask], m_bc[mask], m_ca[mask]], dim=1),
        ], dim=1).reshape(-1, 3))

    if len(result_parts) == 0:
        return torch.empty((0, 3), dtype=torch.int32, device=a.device)
    return torch.cat(result_parts, dim=0)


def triangles_add(
    mu0: torch.Tensor,                  # 点中心位置 (N, 3) / Point center positions
    triangles: torch.Tensor,            # 三角形顶点索引 (T, 3) / Triangle vertex indices
    sigma: torch.Tensor,                # 点尺度参数 (N,) / Point scale parameters
    color_coeffs_points: torch.Tensor,  # 点颜色系数 (N, C) / Point color coefficients
    mask_add: torch.Tensor              # 添加掩码 (T,) bool / Addition mask
):
    """
    @brief 对指定三角面进行细分，在边中点添加新顶点并分裂三角面
           Subdivide specified triangles, add new vertices at edge midpoints and split triangles

    细分流程 / Subdivision Pipeline:
      Phase 1: 索引重映射 -> 将旧顶点索引映射到连续索引
               Index Remapping -> Map old vertex indices to contiguous indices
      Phase 2: 边编码 -> 计算待细分三角面的边编码键
               Edge Encoding -> Compute edge encoded keys for triangles to subdivide
      Phase 3: 中点生成 -> 对唯一边生成中点顶点（位置、sigma、颜色）
               Midpoint Generation -> Generate midpoint vertices for unique edges
      Phase 4: 边-中点映射 -> 建立边到中点顶点的索引映射
               Edge-Midpoint Mapping -> Build edge-to-midpoint vertex index mapping
      Phase 5: 分裂三角面 -> 将每个待细分三角面分裂为 4 个子三角面
               Triangle Splitting -> Split each triangle into 4 sub-triangles
      Phase 6: 共边查找 -> 查找保留三角面与细分三角面的共边
               Shared Edge Lookup -> Find shared edges between retained and subdivided triangles
      Phase 7: 共边分裂 -> 分裂有共边的保留三角面
               Shared Edge Splitting -> Split retained triangles that share edges
      Phase 8: 结果合并 -> 合并所有三角面输出
               Result Merging -> Merge all triangles for output
    """

    if torch.sum(mask_add) == 0:
        return mu0, triangles, color_coeffs_points, sigma

    has_sigma = sigma is not None
    device = mu0.device
    triangles_stay = triangles[~mask_add, :]
    triangles_add = triangles[mask_add, :]
    points_tri_unique = torch.unique(triangles.reshape(-1))
    num_old_points = points_tri_unique.shape[0]

    # ============================================================
    # Phase 1: 索引重映射 / Index Remapping
    # ============================================================

    mu0_new = mu0[points_tri_unique, :]
    if has_sigma:
        sigma = sigma.detach()
        sigma_new = sigma[points_tri_unique]
    else:
        sigma_new = None
    color_coeffs_points_new = color_coeffs_points[points_tri_unique, :]

    old_to_new = torch.full((mu0.shape[0],), -1, dtype=torch.int32, device=device)
    old_to_new[points_tri_unique] = torch.arange(num_old_points, dtype=torch.int32, device=device)
    triangles_add_refreshed = old_to_new[triangles_add]
    triangles_stay_refreshed = old_to_new[triangles_stay]

    # ============================================================
    # Phase 2: 边编码 / Edge Encoding
    # ============================================================

    edge_key_add = _compute_edge_keys(triangles_add_refreshed)

    # ============================================================
    # Phase 3: 中点生成 / Midpoint Generation
    # 功能：对唯一边生成中点顶点（位置、sigma、颜色取平均值）
    # Purpose: Generate midpoint vertices for unique edges (average position, sigma, color)
    # ============================================================

    edge_key_add_flat = edge_key_add.reshape(-1)
    edge_key_add_unique, inverse = torch.unique(edge_key_add_flat, return_inverse=True)
    num_new_edges = edge_key_add_unique.shape[0]

    v1_idx = (edge_key_add_unique >> 32).to(torch.int32)
    v2_idx = (edge_key_add_unique & 0xffffffff).to(torch.int32)

    points_add = (mu0_new[v1_idx] + mu0_new[v2_idx]) / 2.0
    if has_sigma:
        sigma_add = (sigma_new[v1_idx] + sigma_new[v2_idx]) / 2.0
    else:
        sigma_add = None
    color_coeffs_points_add = (color_coeffs_points_new[v1_idx] + color_coeffs_points_new[v2_idx]) / 2.0

    mu0_out = torch.cat([mu0_new, points_add], dim=0)
    sigma_out = torch.cat([sigma_new, sigma_add], dim=0) if has_sigma else None
    color_coeffs_points_out = torch.cat([color_coeffs_points_new, color_coeffs_points_add], dim=0)

    # ============================================================
    # Phase 4: 边-中点映射 / Edge-Midpoint Mapping
    # ============================================================

    points_mid_edge_add = (inverse + num_old_points).to(torch.int32).reshape(-1, 3)

    # ============================================================
    # Phase 5: 分裂三角面 / Triangle Splitting
    # 功能：将每个待细分三角面分裂为 4 个子三角面
    # Purpose: Split each triangle into 4 sub-triangles
    # ============================================================

    n_add = triangles_add_refreshed.shape[0]
    a = triangles_add_refreshed[:, 0]
    b = triangles_add_refreshed[:, 1]
    c = triangles_add_refreshed[:, 2]
    m_ab = points_mid_edge_add[:, 0]
    m_bc = points_mid_edge_add[:, 1]
    m_ca = points_mid_edge_add[:, 2]

    triangles_add_result = torch.stack([
        torch.stack([a, m_ab, m_ca], dim=1),
        torch.stack([m_ab, b, m_bc], dim=1),
        torch.stack([m_ca, m_bc, c], dim=1),
        torch.stack([m_ab, m_bc, m_ca], dim=1),
    ], dim=1).reshape(n_add * 4, 3)

    # ============================================================
    # Phase 6: 共边查找 / Shared Edge Lookup
    # 功能：查找保留三角面与细分三角面的共边（O(n log m) searchsorted）
    # Purpose: Find shared edges between retained and subdivided triangles
    # ============================================================

    edge_key_stay = _compute_edge_keys(triangles_stay_refreshed)
    edge_key_stay_flat = edge_key_stay.reshape(-1)
    pos = torch.searchsorted(edge_key_add_unique, edge_key_stay_flat)
    pos_clamped = pos.clamp(max=num_new_edges - 1)
    valid = (pos < num_new_edges) & (edge_key_add_unique[pos_clamped] == edge_key_stay_flat)
    mid_idx_flat = torch.full((edge_key_stay_flat.shape[0],), -1, dtype=torch.int32, device=device)
    mid_idx_flat[valid] = (pos[valid] + num_old_points).to(torch.int32)
    points_mid_edge_add_stay = mid_idx_flat.reshape(-1, 3)

    # ============================================================
    # Phase 7: 共边分裂 / Shared Edge Splitting
    # 功能：分裂有共边的保留三角面
    # Purpose: Split retained triangles that share edges with subdivided triangles
    # ============================================================

    need_addition = (points_mid_edge_add_stay != -1).any(dim=1)

    if need_addition.any():
        idx_add = need_addition.nonzero().squeeze(-1)
        a_add = triangles_stay_refreshed[idx_add, 0]
        b_add = triangles_stay_refreshed[idx_add, 1]
        c_add = triangles_stay_refreshed[idx_add, 2]
        m_ab_add = points_mid_edge_add_stay[idx_add, 0]
        m_bc_add = points_mid_edge_add_stay[idx_add, 1]
        m_ca_add = points_mid_edge_add_stay[idx_add, 2]

        triangles_addition_result = _split_addition_triangles(
            a_add, b_add, c_add, m_ab_add, m_bc_add, m_ca_add)
        triangles_stay_final = triangles_stay_refreshed[~need_addition]
    else:
        triangles_addition_result = torch.empty((0, 3), dtype=torch.int32, device=device)
        triangles_stay_final = triangles_stay_refreshed

    # ============================================================
    # Phase 8: 结果合并 / Result Merging
    # ============================================================

    triangles_out = torch.cat(
        [triangles_stay_final, triangles_add_result, triangles_addition_result], dim=0)

    print(f"[Add] selected: {n_add} triangles, "
          f"addition: {triangles_addition_result.shape[0]} neighbors")
    print(f"  -> stay: {triangles_stay_final.shape[0]}, add: {triangles_add_result.shape[0]}, "
          f"addition: {triangles_addition_result.shape[0]}")

    return mu0_out, triangles_out, color_coeffs_points_out, sigma_out