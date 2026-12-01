/**
 * @file RasterizeKernels.cuh
 * @brief 概率光栅化 CUDA Kernel 声明 / Probabilistic Rasterization CUDA Kernel Declarations
 *
 * 功能概述 / Overview:
 *   声明所有用于概率光栅化的 CUDA __global__ 函数，包括前向渲染、反向传播
 *   和三角面误差计算所需的 kernel。
 *   Declares all CUDA __global__ functions for probabilistic rasterization, including
 *   kernels for forward rendering, backward propagation, and triangle loss computation.
 *
 * 渲染管线流程 / Rendering Pipeline:
 *   1. preprocessKernel          -> 计算三角形覆盖瓦片信息
 *      Compute triangle tile coverage information
 *   2. setTileTrianglesKernel    -> 构建瓦片-三角形映射表
 *      Build tile-to-triangle mapping table
 *   3. getTileTriRangeKernel     -> 确定每个瓦片的三角形索引范围
 *      Determine triangle index range per tile
 *   4. renderKernel              -> 执行光栅化渲染
 *      Perform rasterization rendering
 *   5. getRelativeNumKernel      -> 统计像素相关点数量
 *      Count per-pixel relative points
 *   6. calProbWeightKernel       -> 计算像素概率权重
 *      Compute per-pixel probabilistic weights
 *
 * 反向传播 / Backward Pass:
 *   7. calGradColorPointSampleFusedKernel  -> 计算颜色梯度
 *      Compute color gradients
 *   8. calGradProbWeightDirectKernel       -> 计算概率权重梯度
 *      Compute probabilistic weight gradients
 *
 * 误差计算 / Loss Computation:
 *   9. getTriPixelSampleLineRangeKernel    -> 获取三角面像素索引范围
 *      Get triangle pixel index ranges
 *   10. calTriLossKernel                   -> 计算三角面误差
 *      Compute triangle losses
 */

#pragma once

#include <torch/extension.h>
#include <cstdio>
#include "stdio.h"
#include <iostream>
#include <tuple>
#include <string>
#include <cuda.h>
#include "cuda_runtime.h"

#include <cuda/std/functional>
#include <cuda/std/tuple>

// ============================================================
// 瓦片与线程块配置常量 / Tile and Thread Block Configuration
// ============================================================
# define BLOCK_U 16        ///< 瓦片 U 方向尺寸（高度方向）/ Tile size in U direction (height)
# define BLOCK_V 16        ///< 瓦片 V 方向尺寸（宽度方向）/ Tile size in V direction (width)
# define BLOCK_SIZE BLOCK_U*BLOCK_V  ///< 瓦片总线程数 / Total threads per tile
# define MAX_RELATIVE 30   ///< 单像素最大相关点数量上限 / Max relative points per pixel

// ============================================================
// 前向渲染 Kernel / Forward Rendering Kernels
// ============================================================

/**
 * @brief 预处理 Kernel：计算三角形覆盖瓦片数量和投影范围
 *        Preprocess Kernel: Compute triangle tile coverage count and projection bounds
 *
 * 线程配置 / Thread Configuration:
 *   - blockIdx.x: 三角形索引批次 / Triangle index batch
 *   - blockIdx.y: 采样索引 / Sample index
 *   - blockIdx.z: 批次索引 / Batch index
 *   - threadIdx:  三角形索引（三维展开为一维）/ Triangle index (3D flattened to 1D)
 *
 * 输出 / Outputs:
 *   @param numCovered         每个三角形覆盖的瓦片数 (B, T, S)
 *                             Number of tiles covered per triangle
 *   @param rangeProjectCovered 投影归一化范围 [uMin, uMax, vMin, vMax] (B, T, S, 4)
 *                              Projected normalized bounds
 */
__global__ void preprocessKernel(
    const float* __restrict__ pointsCamSample,
    const int* __restrict__ triangles,
    const float fx,
    const float fy,
    const float cx,
    const float cy,
    const int width,
    const int height,
    const int batchSize,
    const int numPoints,
    const int numTriangles,
    const int numSample,
    int* __restrict__ numCovered,
    float* __restrict__ rangeProjectCovered
);

/**
 * @brief 瓦片-三角形映射生成 Kernel
 *        Tile-Triangle Mapping Generation Kernel
 *
 * 功能：根据覆盖范围将三角形分配到对应的瓦片中，生成编码了瓦片索引和三角形索引的键值。
 * Assigns triangles to corresponding tiles based on coverage bounds, generating keys
 * that encode both tile index and triangle index.
 *
 * 线程配置 / Thread Configuration:
 *   - blockIdx.x: 三角形索引批次 / Triangle index batch
 *   - blockIdx.y: 采样索引 / Sample index
 *   - blockIdx.z: 批次索引 / Batch index
 *   - threadIdx:  三角形索引（三维展开为一维）/ Triangle index (3D flattened to 1D)
 *
 * 输出 / Output:
 *   @param tileTriangles 编码后的瓦片-三角形键值 (B, numTileTriALL, S)
 *                        Encoded tile-triangle keys, format: (tileIdx << 32) | triIdx
 */
__global__ void setTileTrianglesKernel(
	const int* __restrict__ numCovered,
    const float* __restrict__ rangeProjectCovered,
    const int* __restrict__ idxTriTileTri,
    const int width,
    const int height,
    const int batchSize,
    const int numTileTriALL,
    const int numPoints,
    const int numTriangles,
    const int numSample,
    int64_t* __restrict__ tileTriangles
);

/**
 * @brief 瓦片三角形范围计算 Kernel
 *        Tile Triangle Range Computation Kernel
 *
 * 功能：遍历排序后的瓦片-三角形映射表，确定每个瓦片对应的三角形索引起止范围。
 * Iterates through the sorted tile-triangle mapping table to determine the start and
 * end range of triangle indices for each tile.
 *
 * 线程配置 / Thread Configuration:
 *   - blockIdx.x: 映射表索引批次 / Mapping table index batch
 *   - blockIdx.y: 采样索引 / Sample index
 *   - blockIdx.z: 批次索引 / Batch index
 *   - threadIdx:  映射表索引（三维展开为一维）/ Mapping table index (3D flattened to 1D)
 *
 * 输出 / Outputs:
 *   @param tileTriRange 每个瓦片的三角形索引起止范围 (B, numTiles, S, 2)
 *                       Start/end triangle index range per tile
 *   @param triIndex     每个映射条目对应的三角形索引 (B, numTileTriALL, S)
 *                       Triangle index for each mapping entry
 */
__global__ void getTileTriRangeKernel(
    const int64_t* __restrict__ tileTriangles,
    const int width,
    const int height,
    const int batchSize,
    const int numTileTriALL,
    const int numSample,
    int* __restrict__ tileTriRange,
    int* __restrict__ triIndex
);

/**
 * @brief 渲染 Kernel：执行三角形光栅化和深度测试
 *        Render Kernel: Perform triangle rasterization and depth testing
 *
 * 功能：对每个瓦片内的像素，遍历覆盖的三角形，使用边函数判断点是否在三角形内，
 *       执行深度测试并记录最近三角形的颜色和权重。
 * For each pixel within a tile, iterates over covering triangles, uses edge functions
 * to test point-in-triangle, performs depth testing, and records the color and weights
 * of the closest triangle.
 *
 * 线程配置 / Thread Configuration:
 *   - blockIdx.x: 瓦片索引 / Tile index
 *   - blockIdx.y: 采样索引 / Sample index
 *   - blockIdx.z: 批次索引 / Batch index
 *   - threadIdx.x: 像素 U 坐标（瓦片内）/ Pixel U coordinate (within tile)
 *   - threadIdx.y: 像素 V 坐标（瓦片内）/ Pixel V coordinate (within tile)
 *   - threadIdx.z: 颜色通道索引 / Color channel index
 *
 * 共享内存 / Shared Memory:
 *   使用 BLOCK_SIZE 大小的共享内存缓存三角形顶点坐标、per-sample颜色和边函数系数，
 *   减少全局内存访问延迟。
 *   Uses shared memory of size BLOCK_SIZE to cache triangle vertex coordinates,
 *   per-sample colors, and edge function coefficients, reducing global memory access latency.
 *
 * 输出 / Outputs:
 *   @param imgSample      渲染图像 (B, H, W, S, 3) / Rendered image
 *   @param depthSample    深度图 (B, H, W, S) / Depth map
 *   @param triPixelSample 像素对应三角形索引 (B, H, W, S) / Per-pixel triangle index
 *   @param imgWeightSample 重心权重 (B, H, W, S, 3) / Barycentric weights
 */
__global__ void renderKernel(
	const int* __restrict__ tileTriRange,
    const int* __restrict__ triIndex,
    const float* __restrict__ pointsCamSample,
    const int* __restrict__ triangles,
    const float* __restrict__ colorPoints,
    const float fx,
    const float fy,
    const float cx,
    const float cy,
    const int width,
    const int height,
    const int batchSize,
    const int numTileTriALL,
    const int numPoints,
    const int numTriangles,
    const int numSample,
    float* __restrict__ imgSample,
    float* __restrict__ depthSample,
    int* __restrict__ triPixelSample,
    float* __restrict__ imgWeightSample
);

/**
 * @brief 相关点数量统计 Kernel
 *        Relative Points Count Kernel
 *
 * 功能：遍历像素在所有采样中命中的三角形，收集不重复的顶点索引，
 *       用于后续概率权重计算。
 * Iterates through triangles hit by a pixel across all samples, collects unique
 * vertex indices for subsequent probabilistic weight computation.
 *
 * 线程配置 / Thread Configuration:
 *   - blockIdx.x: 像素行索引批次 / Pixel row index batch
 *   - blockIdx.z: 批次索引 / Batch index
 *   - threadIdx:  像素索引（三维展开为一维）/ Pixel index (3D flattened to 1D)
 *
 * 输出 / Outputs:
 *   @param imgRelativeBuff 相关点索引缓冲区 (B, H*W, MAX_RELATIVE)
 *                          Relative point index buffer
 *   @param imgRelativeNum  每个像素的相关点数量 (B, H*W)
 *                          Number of relative points per pixel
 */
__global__ void getRelativeNumKernel(
	const int* __restrict__ triPixelSample,
	const int* __restrict__ triangles,
    const int height,
    const int width,
    const int numTriangles,
    const int numSample,
    const int batchSize,
    const int numBuff,
    int* __restrict__ imgRelativeBuff,
    int* __restrict__ imgRelativeNum
);

/**
 * @brief 概率权重计算 Kernel
 *        Probabilistic Weight Computation Kernel
 *
 * 功能：根据相关点及其采样权重，计算每个像素的综合概率权重。
 * Computes the aggregated probabilistic weight for each pixel based on
 * relative points and their sampling weights.
 *
 * 线程配置 / Thread Configuration:
 *   - blockIdx.x: 像素行索引批次 / Pixel row index batch
 *   - blockIdx.z: 批次索引 / Batch index
 *   - threadIdx:  像素索引（三维展开为一维）/ Pixel index (3D flattened to 1D)
 *
 * 输出 / Outputs:
 *   @param imgRelative         扁平化的相关点索引 (B, numRelativeMax)
 *                              Flattened relative point indices
 *   @param imgRelativeBE       每个像素相关点的起止索引 (B, H, W, 2)
 *                              Start/end indices of relative points per pixel
 *   @param imgProbWeightSample 每个像素的概率权重 (B, H, W, S)
 *                              Probabilistic weights per pixel
 */
__global__ void calProbWeightKernel(
    const int* __restrict__ imgRelativeBuff,
    const int* __restrict__ imgRelativeNum,
    const int* __restrict__ imgRelativeNumCumsum,
    const float* __restrict__ probWeightPointsSample,
    const int height,
    const int width,
    const int numPoints,
    const int numSample,
    const int batchSize,
    const int numBuff,
    const int numRelativeMax,
    int* __restrict__ imgRelative,
    int* __restrict__ imgRelativeBE,
    float* __restrict__ imgProbWeightSample
);


// ============================================================
// 反向传播 Kernel / Backward Propagation Kernels
// ============================================================

/**
 * @brief 融合颜色梯度计算 Kernel
 *        Fused Color Gradient Computation Kernel
 *
 * 功能：在 kernel 内直接完成梯度乘法并通过 atomicAdd 累加到点颜色梯度，
 *       避免中间张量分配。
 * Performs gradient multiplication directly within the kernel and accumulates
 * to point color gradients via atomicAdd, avoiding intermediate tensor allocation.
 *
 * 线程配置 / Thread Configuration:
 *   - blockIdx.x: 像素索引批次 / Pixel index batch
 *   - blockIdx.y: 采样索引 / Sample index
 *   - blockIdx.z: 批次索引 / Batch index
 *   - threadIdx.x: 线程索引（256 threads per block）/ Thread index
 *
 * 输出 / Output:
 *   @param grad_colorPointsSample 颜色梯度 (B, N, S, 3) / Color gradients
 */
__global__ void calGradColorPointSampleFusedKernel(
    const int *__restrict__ triPixelSample,
    const int *__restrict__ triangles,
    const float *__restrict__ grad_imgRender,
    const float *__restrict__ imgProbWeightSample,
    const float *__restrict__ imgWeightSample,
    const int batchSize, const int height, const int width,
    const int numSample, const int numPoints,
    float *__restrict__ grad_colorPointsSample
);

/**
 * @brief 概率权重梯度计算 Kernel
 *        Probabilistic Weight Gradient Computation Kernel
 *
 * 功能：遍历像素的相关点，通过 atomicAdd 累加概率权重梯度。
 * Iterates through relative points of each pixel and accumulates probabilistic
 * weight gradients via atomicAdd.
 *
 * 线程配置 / Thread Configuration:
 *   - blockIdx.x: 像素索引批次 / Pixel index batch
 *   - blockIdx.y: 采样索引 / Sample index
 *   - blockIdx.z: 批次索引 / Batch index
 *   - threadIdx.x: 线程索引（256 threads per block）/ Thread index
 *
 * 输出 / Output:
 *   @param grad_probWeightPointsSample 概率权重梯度 (B, N, S) / Probabilistic weight gradients
 */
__global__ void calGradProbWeightDirectKernel(
    const float *__restrict__ grad_imgProbWeightSample,
    const int *__restrict__ imgRelative,
    const int *__restrict__ imgRelativeBE,
    const float *__restrict__ probWeightPointsSample,
    const float *__restrict__ imgProbWeightSample,
    const int batchSize, const int height, const int width,
    const int numSample, const int numRelativeMax, const int numPoints,
    float *__restrict__ grad_probWeightPointsSample
);


// ============================================================
// 误差计算 Kernel / Loss Computation Kernels
// ============================================================

/**
 * @brief 三角面像素索引范围获取 Kernel
 *        Triangle Pixel Index Range Retrieval Kernel
 *
 * 功能：根据排序后的像素-三角形索引，确定每个三角形在排序数组中的起止位置。
 * Determines the start and end positions of each triangle in the sorted array
 * based on sorted pixel-triangle indices.
 *
 * 线程配置 / Thread Configuration:
 *   - blockIdx.x: 像素索引批次 / Pixel index batch
 *   - blockIdx.y: 采样索引 / Sample index
 *   - blockIdx.z: 批次索引 / Batch index
 *   - threadIdx:  像素索引（三维展开为一维）/ Pixel index (3D flattened to 1D)
 *
 * 输出 / Output:
 *   @param triPixelSampleSortedRange 每个三角形的像素索引范围 (B, T, S, 2)
 *                                    Pixel index range per triangle
 */
__global__ void getTriPixelSampleLineRangeKernel(
    const int* __restrict__ triPixelSampleSorted,
    const int batchSize,
    const int numSample,
    const int numTriangles,
    const int width,
    const int height,
    int* __restrict__ triPixelSampleSortedRange
);

/**
 * @brief 三角面误差计算 Kernel
 *        Triangle Loss Computation Kernel
 *
 * 功能：根据像素误差和三角面覆盖范围，计算每个三角形的平均误差、最大误差和最小误差。
 * Computes the average, maximum, and minimum loss for each triangle based on
 * pixel losses and triangle coverage.
 *
 * 线程配置 / Thread Configuration:
 *   - blockIdx.x: 三角形索引批次 / Triangle index batch
 *   - blockIdx.y: 采样索引 / Sample index
 *   - blockIdx.z: 批次索引 / Batch index
 *   - threadIdx:  三角形索引（三维展开为一维）/ Triangle index (3D flattened to 1D)
 *
 * 输出 / Outputs:
 *   @param triLoss     三角形平均误差 (B, T, S) / Triangle average loss
 *   @param triLossMax  三角形最大误差 (B, T, S) / Triangle maximum loss
 *   @param triLossMin  三角形最小误差 (B, T, S) / Triangle minimum loss
 */
__global__ void calTriLossKernel(
    const float* __restrict__ lossImgSorted,
    const int* __restrict__ triPixelSampleSortedRange,
    const int batchSize,
    const int numTriangles,
    const int numSample,
    const int width,
    const int height,
    float* __restrict__ triLoss,
    float* __restrict__ triLossMax,
    float* __restrict__ triLossMin
);