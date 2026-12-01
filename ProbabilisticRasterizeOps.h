/**
 * @file ProbabilisticRasterizeOps.h
 * @brief 概率光栅化 CUDA 操作接口 / Probabilistic Rasterization CUDA Operation Interfaces
 *
 * 功能概述 / Overview:
 *   声明供 Python 端调用的 CUDA 操作函数，包括前向渲染、反向传播和三角面误差计算。
 *   这些函数是 PyTorch C++ Extension 的入口点，通过 ext.cpp 中的 PYBIND11_MODULE 暴露给 Python。
 *   Declares CUDA operation functions callable from Python, including forward rendering,
 *   backward propagation, and triangle loss computation. These functions serve as entry
 *   points for PyTorch C++ Extension, exposed to Python via PYBIND11_MODULE in ext.cpp.
 *
 * 调用关系 / Call Chain:
 *   Python (__init__.py)
 *     -> ext.cpp (PYBIND11_MODULE)
 *       -> ProbabilisticRasterizeOps.cu (CUDA operations)
 *         -> RasterizeKernels.cu (CUDA kernels)
 */

#pragma once

#include <torch/torch.h>
#include <torch/extension.h>

#include <cstdio>
#include "stdio.h"
#include <iostream>
#include <tuple>
#include <string>
#include <cuda.h>
#include "cuda_runtime.h"

// ============================================================
// 瓦片与线程块配置常量 / Tile and Thread Block Configuration
// ============================================================
# define BLOCK_U 16        ///< 瓦片 U 方向尺寸（高度方向）/ Tile size in U direction (height)
# define BLOCK_V 16        ///< 瓦片 V 方向尺寸（宽度方向）/ Tile size in V direction (width)
# define BLOCK_SIZE BLOCK_U*BLOCK_V  ///< 瓦片总线程数 / Total threads per tile

// ============================================================
// 前向传播 / Forward Propagation
// ============================================================

/**
 * @brief 概率光栅化前向传播 / Forward Pass for Probabilistic Rasterization
 *
 * 功能描述 / Description:
 *   将相机坐标系下的采样点投影到图像空间，通过三角形覆盖计算、瓦片分配、
 *   光栅化渲染和概率权重计算，生成最终的渲染图像和深度图。
 *   Projects sampled points from camera coordinates to image space, and generates
 *   the final rendered image and depth map through triangle coverage computation,
 *   tile assignment, rasterization rendering, and probabilistic weight calculation.
 *
 * 输入参数 / Parameters:
 *   @param pointsCamSample        采样点相机坐标 (B, N, S, 3)
 *                                 Sampled points in camera coordinates
 *   @param pointsCam              中心点相机坐标 (B, N, 3)
 *                                 Center points in camera coordinates
 *   @param colors                 点颜色属性 (B, N, S, 3) per-sample
 *                                 Point color attributes (B, N, S, 3) per-sample
 *   @param triangles              三角形顶点索引 (T, 3)
 *                                 Triangle vertex indices
 *   @param probWeightPointsSample 点采样权重 (B, N, S)
 *                                 Point sampling weights
 *   @param fx, fy, cx, cy         相机内参 / Camera intrinsics
 *   @param width, height          图像尺寸（像素）/ Image dimensions in pixels
 *   @param batchSize              批次大小 / Batch size
 *   @param numPoints              点数量 / Number of points
 *   @param numTriangles           三角形数量 / Number of triangles
 *   @param numSample              采样数量 / Number of samples
 *
 * 返回值 / Returns:
 *   tuple<
 *     imgSample,              // 渲染图像 (B, H, W, S, 3) / Rendered image
 *     depthSample,            // 深度图 (B, H, W, S) / Depth map
 *     triPixelSample,         // 像素三角形索引 (B, H, W, S) / Per-pixel triangle index
 *     imgWeightSample,        // 重心权重 (B, H, W, S, 3) / Barycentric weights
 *     imgProbWeightSample,    // 概率权重 (B, H, W, S) / Probabilistic weights
 *     imgRelative,            // 相关点索引 (B, numRelativeMax) / Relative point indices
 *     imgRelativeBE           // 相关点起止索引 (B, H, W, 2) / Relative point start/end indices
 *   >
 */
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
probabilisticRasterizeCuda(
    const torch::Tensor& pointsCamSample,
	const torch::Tensor& pointsCam,
    const torch::Tensor& colors,
    const torch::Tensor& triangles,
    const torch::Tensor& probWeightPointsSample,
    const float fx,
    const float fy,
    const float cx,
    const float cy,
    const int width,
    const int height,
    const int batchSize,
    const int numPoints,
    const int numTriangles,
    const int numSample
);


// ============================================================
// 反向传播 / Backward Propagation
// ============================================================

/**
 * @brief 概率光栅化反向传播（融合版）/ Backward Pass for Probabilistic Rasterization (Fused)
 *
 * 功能描述 / Description:
 *   根据前向传播的输出和损失梯度，计算颜色梯度和概率权重梯度。
 *   采用融合 kernel 设计，直接在 CUDA kernel 内完成梯度乘法并通过 atomicAdd 累加，
 *   避免中间张量分配，提升反向传播效率。
 *   Computes color gradients and probabilistic weight gradients based on forward pass
 *   outputs and loss gradients. Uses a fused kernel design that performs gradient
 *   multiplication directly within CUDA kernels and accumulates via atomicAdd,
 *   avoiding intermediate tensor allocation for improved backward pass efficiency.
 *
 * 输入参数 / Parameters:
 *   @param triPixelSample           像素三角形索引 (B, H, W, S)
 *                                   Per-pixel triangle index
 *   @param triangles                三角形顶点索引 (T, 3)
 *                                   Triangle vertex indices
 *   @param grad_imgRender           渲染图像梯度 (B, H, W, 3)
 *                                   Rendered image gradient
 *   @param imgProbWeightSample      概率权重 (B, H, W, S)
 *                                   Probabilistic weights
 *   @param imgWeightSample          重心权重 (B, H, W, S, 3)
 *                                   Barycentric weights
 *   @param imgRelative              相关点索引 (B, numRelativeMax)
 *                                   Relative point indices
 *   @param imgRelativeBE            相关点起止索引 (B, H, W, 2)
 *                                   Relative point start/end indices
 *   @param grad_imgProbWeightSample 概率权重梯度 (B, H*W, S)
 *                                   Probabilistic weight gradient
 *   @param probWeightPointsSample   点采样权重 (B, N, S)
 *                                   Point sampling weights
 *   @param batchSize                批次大小 / Batch size
 *   @param numPoints                点数量 / Number of points
 *   @param numTriangles             三角形数量 / Number of triangles
 *   @param numSample                采样数量 / Number of samples
 *   @param numRelativeMax           最大相关点数量 / Maximum relative points
 *   @param width, height            图像尺寸 / Image dimensions
 *
 * 返回值 / Returns:
 *   tuple<
 *     grad_probWeightPointsSample,  // 概率权重梯度 (B, N, S) / Probabilistic weight gradients
 *     grad_colorPointsSample        // 颜色梯度 (B, N, S, 3) / Color gradients
 *   >
 */
std::tuple<torch::Tensor, torch::Tensor>
probabilisticRasterizeBackwardCuda(
    const torch::Tensor &triPixelSample,
    const torch::Tensor &triangles,
    const torch::Tensor &grad_imgRender,
    const torch::Tensor &imgProbWeightSample,
    const torch::Tensor &imgWeightSample,
    const torch::Tensor &imgRelative,
    const torch::Tensor &imgRelativeBE,
    const torch::Tensor &grad_imgProbWeightSample,
    const torch::Tensor &probWeightPointsSample,
    const int batchSize,
    const int numPoints,
    const int numTriangles,
    const int numSample,
    const int numRelativeMax,
    const int width,
    const int height
);


// ============================================================
// 误差计算 / Loss Computation
// ============================================================

/**
 * @brief 三角面误差计算 / Triangle Loss Computation
 *
 * 功能描述 / Description:
 *   根据像素误差图像和像素对应的三角形索引，计算每个三角形的平均误差、
 *   最大误差和最小误差。用于三角面质量评估和自适应细分/删除。
 *   Computes the average, maximum, and minimum loss for each triangle based on
 *   the per-pixel loss image and pixel-to-triangle assignments. Used for triangle
 *   quality evaluation and adaptive subdivision/removal.
 *
 * 输入参数 / Parameters:
 *   @param lossImgSorted        排序后的像素误差 (B, H*W, S)
 *                               Sorted per-pixel loss
 *   @param triPixelSampleSorted 排序后的像素三角形索引 (B, H*W, S)
 *                               Sorted per-pixel triangle index
 *   @param batchSize            批次大小 / Batch size
 *   @param numTriangles         三角形数量 / Number of triangles
 *   @param numSample            采样数量 / Number of samples
 *   @param width, height        图像尺寸 / Image dimensions
 *
 * 返回值 / Returns:
 *   tuple<
 *     triLoss,      // 三角形平均误差 (B, T, S) / Triangle average loss
 *     triLossMax,   // 三角形最大误差 (B, T, S) / Triangle maximum loss
 *     triLossMin    // 三角形最小误差 (B, T, S) / Triangle minimum loss
 *   >
 */
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
calTriLossCuda(
    const torch::Tensor& lossImgSorted,
    const torch::Tensor& triPixelSampleSorted,
    const int batchSize,
    const int numTriangles,
    const int numSample,
    const int width,
    const int height
);