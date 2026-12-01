/**
 * @file ProbabilisticRasterizeOps.cu
 * @brief 概率光栅化 CUDA 操作实现 / Probabilistic Rasterization CUDA Operation Implementations
 *
 * 功能概述 / Overview:
 *   实现三个供 Python 端调用的 CUDA 操作函数：
 *   - probabilisticRasterizeCuda: 前向渲染管线
 *   - probabilisticRasterizeBackwardCuda: 反向传播管线（融合版）
 *   - calTriLossCuda: 三角面误差计算
 *
 *   Implements three CUDA operation functions callable from Python:
 *   - probabilisticRasterizeCuda: Forward rendering pipeline
 *   - probabilisticRasterizeBackwardCuda: Backward propagation pipeline (fused)
 *   - calTriLossCuda: Triangle loss computation
 *
 * 这些函数是 PyTorch C++ Extension 的核心实现，通过 ext.cpp 中的 PYBIND11_MODULE 暴露给 Python。
 * These functions are the core implementation of PyTorch C++ Extension, exposed to Python
 * via PYBIND11_MODULE in ext.cpp.
 */

#include "ProbabilisticRasterizeOps.h"
#include "RasterizeKernels.cuh"

// ============================================================
// 辅助宏 / Helper Macros
// ============================================================

/**
 * @brief CUDA 错误检查宏 / CUDA Error Check Macro
 *
 * 在每次 kernel 调用后检查 CUDA 错误，如果出错则打印错误信息并终止程序。
 * Checks CUDA errors after each kernel call, prints error message and exits on failure.
 */
#define CHECK_CUDA_ERROR() \
    do { \
        cudaError_t err = cudaGetLastError(); \
        if (err != cudaSuccess) { \
            std::cout << "CUDA error: " << cudaGetErrorString(err) << std::endl; \
            std::exit(1); \
        } \
        cudaDeviceSynchronize(); \
    } while (0)

// ============================================================
// 前向传播 / Forward Propagation
// ============================================================

/**
 * @brief 概率光栅化前向传播 / Forward Pass for Probabilistic Rasterization
 *
 * 渲染管线流程 / Rendering Pipeline:
 *   Phase 1: 数据预处理 -> 确保输入张量内存连续
 *            Data Preprocessing -> Ensure input tensors are memory-contiguous
 *   Phase 2: 三角形覆盖计算 -> preprocessKernel
 *            Triangle Coverage Computation -> preprocessKernel
 *   Phase 3: 瓦片-三角形映射 -> setTileTrianglesKernel
 *            Tile-Triangle Mapping -> setTileTrianglesKernel
 *   Phase 4: 瓦片范围计算 -> getTileTriRangeKernel
 *            Tile Range Computation -> getTileTriRangeKernel
 *   Phase 5: 光栅化渲染 -> renderKernel
 *            Rasterization Rendering -> renderKernel
 *   Phase 6: 相关点统计 -> getRelativeNumKernel
 *            Relative Points Statistics -> getRelativeNumKernel
 *   Phase 7: 概率权重计算 -> calProbWeightKernel
 *            Probabilistic Weight Computation -> calProbWeightKernel
 */
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
probabilisticRasterizeCuda(
    const torch::Tensor &pointsCamSample,       ///< 采样点相机坐标 (B, N, S, 3) / Sampled points in camera coords
    const torch::Tensor &pointsCam,             ///< 中心点相机坐标 (B, N, 3) / Center points in camera coords
    const torch::Tensor &colorPoints,           ///< 点颜色属性 (B, N, S, 3) per-sample / Point color attributes (per-sample)
    const torch::Tensor &triangles,             ///< 三角形顶点索引 (T, 3) int32 / Triangle vertex indices
    const torch::Tensor &probWeightPointsSample,///< 点采样权重 (B, N, S) / Point sampling weights
    const float fx,                             ///< 相机焦距 x / Focal length x
    const float fy,                             ///< 相机焦距 y / Focal length y
    const float cx,                             ///< 主点 x / Principal point x
    const float cy,                             ///< 主点 y / Principal point y
    const int width,                            ///< 图像宽度 / Image width
    const int height,                           ///< 图像高度 / Image height
    const int batchSize,                        ///< 批次大小 / Batch size
    const int numPoints,                        ///< 点数量 / Number of points
    const int numTriangles,                     ///< 三角形数量 / Number of triangles
    const int numSample)                        ///< 采样数量 / Number of samples
{
    // ============================================================
    // Phase 1: 数据预处理 / Data Preprocessing
    // 功能：设置设备上下文，确保输入张量内存连续
    // Purpose: Set device context, ensure input tensors are memory-contiguous
    // ============================================================

    // --- 设置 CUDA 设备 / Set CUDA Device ---
    torch::Device device = pointsCamSample.device();
    if (device.is_cuda()) {
        int deviceIndex = device.index();
        cudaSetDevice(deviceIndex);
    }

    // --- 确保输入张量内存连续 / Ensure Input Tensors Are Memory-Contiguous ---
    // CUDA kernel 要求输入数据在内存中连续存储
    // CUDA kernels require input data to be stored contiguously in memory
    torch::Tensor pointsCamSample_c = pointsCamSample.contiguous();
    torch::Tensor pointsCam_c = pointsCam.contiguous();
    torch::Tensor colorPoints_c = colorPoints.contiguous();
    torch::Tensor triangles_c = triangles.contiguous();
    torch::Tensor probWeightPointsSample_c = probWeightPointsSample.contiguous();

    // 持有 contiguous 张量引用，确保生命周期覆盖整个函数
    // Hold contiguous tensor references to ensure lifetime covers the entire function
    cudaDeviceSynchronize();

    // --- 获取设备指针 / Obtain Device Pointers ---
    const float *pointsCamSampleContiguous = pointsCamSample_c.data_ptr<float>();
    const float *pointsCamContiguous = pointsCam_c.data_ptr<float>();
    const float *colorPointsContiguous = colorPoints_c.data_ptr<float>();
    const int *trianglesContiguous = triangles_c.data_ptr<int>();
    const float *probWeightPointsSampleContiguous = probWeightPointsSample_c.data_ptr<float>();

    // ============================================================
    // Phase 2: 三角形覆盖计算 / Triangle Coverage Computation
    // 功能：计算每个三角形覆盖的瓦片数量和投影范围
    // Purpose: Compute tile coverage count and projection bounds per triangle
    // ============================================================

    // --- 创建输出张量 / Create Output Tensors ---
    auto opts_i32 = torch::TensorOptions().device(device).dtype(torch::kInt32);
    auto opts_f32 = torch::TensorOptions().device(device).dtype(torch::kFloat32);
    auto opts_i64 = torch::TensorOptions().device(device).dtype(torch::kInt64);

    // 每个三角形覆盖的瓦片数量 / Number of tiles covered per triangle
    torch::Tensor numCovered = torch::zeros({batchSize, numTriangles, numSample}, opts_i32);

    // 投影归一化范围 [uMin, uMax, vMin, vMax] / Projected normalized bounds
    torch::Tensor rangeProjectCoverd = torch::zeros({batchSize, numTriangles, numSample, 4}, opts_f32);

    int *numCoveredContiguous = numCovered.contiguous().data_ptr<int>();
    float *rangeProjectCoveredContiguous = rangeProjectCoverd.contiguous().data_ptr<float>();

    // --- 安全检查：三角形数量上限 / Safety Check: Triangle Count Upper Limit ---
    if (numTriangles > 1024 * 1024 * 100)
    {
        std::cout << "numTriangles: " << numTriangles << std::endl;
        std::cout << "too large" << std::endl;
    }

    // --- 配置 Kernel 线程 / Configure Kernel Threads ---
    dim3 gridSize((numTriangles + 1023) / 1024, numSample, batchSize);
    dim3 blockSize(16, 16, 4);

    // --- 启动 preprocessKernel / Launch preprocessKernel ---
    preprocessKernel<<<gridSize, blockSize>>>(
        pointsCamSampleContiguous,
        trianglesContiguous,
        fx, fy, cx, cy,
        width, height,
        batchSize, numPoints, numTriangles, numSample,
        numCoveredContiguous,
        rangeProjectCoveredContiguous);
    CHECK_CUDA_ERROR();

    // ============================================================
    // Phase 3: 瓦片-三角形映射 / Tile-Triangle Mapping
    // 功能：通过 cumsum 计算每个三角形的写入起始位置，生成编码键值
    // Purpose: Compute write start positions via cumsum, generate encoded keys
    // ============================================================

    // --- 计算累积和确定写入位置 / Compute Cumulative Sum for Write Positions ---
    // permute 使 cumsum 在连续的 dim 上运行 (stride=1)，避免原 (B,T,S) 上 cumsum dim=1 的 stride=5
    // Permute to make cumsum run on contiguous dim (stride=1), avoiding stride=5 on original (B,T,S) cumsum dim=1
    torch::Tensor numCoveredPerm = numCovered.permute({0, 2, 1}).contiguous(); // (B, S, T)
    torch::Tensor idxTriTileTriPerm = torch::cumsum(numCoveredPerm, 2).to(torch::kInt32);

    // 取每个 sample 的最大值作为总映射表大小
    // Take max across samples as total mapping table size
    int numTileTriALL = std::max(torch::max(idxTriTileTriPerm.select(2, -1)).item<int>(), 1);

    // 转回原始维度供 setTileTrianglesKernel 使用
    // Permute back to original dimensions for setTileTrianglesKernel
    torch::Tensor idxTriTileTri = idxTriTileTriPerm.permute({0, 2, 1}).contiguous();
    int *idxTriTileTriContiguous = idxTriTileTri.contiguous().data_ptr<int>();

    // --- 创建瓦片-三角形映射表 / Create Tile-Triangle Mapping Table ---
    // 用 -1 填充，表示无效条目 / Fill with -1 to indicate invalid entries
    torch::Tensor tileTriangles = torch::full({batchSize, numTileTriALL, numSample}, -1, opts_i64);
    int64_t *tileTrianglesContiguous = tileTriangles.contiguous().data_ptr<int64_t>();

    // --- 启动 setTileTrianglesKernel / Launch setTileTrianglesKernel ---
    setTileTrianglesKernel<<<gridSize, blockSize>>>(
        numCoveredContiguous,
        rangeProjectCoveredContiguous,
        idxTriTileTriContiguous,
        width, height,
        batchSize, numTileTriALL,
        numPoints, numTriangles, numSample,
        tileTrianglesContiguous);
    CHECK_CUDA_ERROR();

    // ============================================================
    // Phase 4: 瓦片范围计算 / Tile Range Computation
    // 功能：排序映射表，确定每个瓦片的三角形索引起止范围
    // Purpose: Sort mapping table, determine triangle index range per tile
    // ============================================================

    // --- 排序瓦片-三角形映射表 / Sort Tile-Triangle Mapping Table ---
    // 排序后相同瓦片的条目会相邻，便于范围查找
    // After sorting, entries of the same tile become adjacent for range lookup
    auto [tileTrianglesSorted, _] = torch::sort(tileTriangles, 1);
    tileTrianglesSorted = tileTrianglesSorted.contiguous();
    CHECK_CUDA_ERROR();

    // --- 创建范围查找输出张量 / Create Range Lookup Output Tensors ---
    torch::Tensor tileTriRange = torch::full(
        {batchSize, (width / BLOCK_V + 1) * (height / BLOCK_U + 1), numSample, 2}, -1, opts_i32);
    int *tileTriRangeContiguous = tileTriRange.contiguous().data_ptr<int>();

    torch::Tensor triIndex = torch::zeros({batchSize, numTileTriALL, numSample}, opts_i32);
    int *triIndexContiguous = triIndex.contiguous().data_ptr<int>();

    // --- 启动 getTileTriRangeKernel / Launch getTileTriRangeKernel ---
    dim3 gridSizeKey((numTileTriALL + 1023) / 1024, numSample, batchSize);
    dim3 blockSizeKey(16, 16, 4);

    getTileTriRangeKernel<<<gridSizeKey, blockSizeKey>>>(
        tileTrianglesSorted.data_ptr<int64_t>(),
        width, height,
        batchSize, numTileTriALL, numSample,
        tileTriRangeContiguous,
        triIndexContiguous);
    CHECK_CUDA_ERROR();

    // ============================================================
    // Phase 5: 光栅化渲染 / Rasterization Rendering
    // 功能：执行三角形光栅化，生成图像、深度图和重心权重
    // Purpose: Perform triangle rasterization, generate image, depth map, and barycentric weights
    // ============================================================

    // --- 创建渲染输出张量 / Create Rendering Output Tensors ---
    torch::Tensor imgSample = torch::zeros({batchSize, height, width, numSample, 3}, opts_f32);
    torch::Tensor depthSample = torch::zeros({batchSize, height, width, numSample}, opts_f32);
    torch::Tensor triPixelSample = torch::zeros({batchSize, height, width, numSample}, opts_i32);
    torch::Tensor imgWeightSample = torch::zeros({batchSize, height, width, numSample, 3}, opts_f32); // alpha, beta, gamma

    float *imgSampleContiguous = imgSample.contiguous().data_ptr<float>();
    float *depthSampleContiguous = depthSample.contiguous().data_ptr<float>();
    int *triPixelSampleContiguous = triPixelSample.contiguous().data_ptr<int>();
    float *imgWeightSampleContiguous = imgWeightSample.contiguous().data_ptr<float>();

    // --- 启动 renderKernel / Launch renderKernel ---
    dim3 gridSizeRaster((height / BLOCK_U + 1) * (width / BLOCK_V + 1), numSample, batchSize);
    dim3 blockSizeRaster(BLOCK_V, BLOCK_U, 3);

    renderKernel<<<gridSizeRaster, blockSizeRaster>>>(
        tileTriRangeContiguous,
        triIndexContiguous,
        pointsCamSampleContiguous,
        trianglesContiguous,
        colorPointsContiguous,
        fx, fy, cx, cy,
        width, height,
        batchSize, numTileTriALL,
        numPoints, numTriangles, numSample,
        imgSampleContiguous,
        depthSampleContiguous,
        triPixelSampleContiguous,
        imgWeightSampleContiguous);
    CHECK_CUDA_ERROR();

    // ============================================================
    // Phase 6: 相关点统计 / Relative Points Statistics
    // 功能：统计每个像素在所有采样中命中的不重复顶点
    // Purpose: Count unique vertices hit by each pixel across all samples
    // ============================================================

    // --- 创建相关点缓冲区 / Create Relative Point Buffer ---
    torch::Tensor imgRelativeBuff = torch::full({batchSize, height * width, MAX_RELATIVE}, -1, opts_i32);
    torch::Tensor imgRelativeNum = torch::zeros({batchSize, height * width}, opts_i32);

    int *imgRelativeBuffContiguous = imgRelativeBuff.contiguous().data_ptr<int>();
    int *imgRelativeNumContiguous = imgRelativeNum.contiguous().data_ptr<int>();

    // --- 启动 getRelativeNumKernel / Launch getRelativeNumKernel ---
    dim3 gridSizeRelative((height * width + 1023) / 1024, 1, batchSize);
    dim3 blockSizeRelative(16, 16, 4);

    getRelativeNumKernel<<<gridSizeRelative, blockSizeRelative>>>(
        triPixelSampleContiguous,
        trianglesContiguous,
        height, width,
        numTriangles, numSample, batchSize,
        MAX_RELATIVE,
        imgRelativeBuffContiguous,
        imgRelativeNumContiguous);
    CHECK_CUDA_ERROR();

    // ============================================================
    // Phase 7: 概率权重计算 / Probabilistic Weight Computation
    // 功能：根据相关点及其采样权重，计算每个像素的综合概率权重
    // Purpose: Compute aggregated probabilistic weights per pixel from relative points
    // ============================================================

    // --- 计算相关点累积和 / Compute Relative Point Cumulative Sum ---
    torch::Tensor imgRelativeNumCumsum = torch::cumsum(imgRelativeNum, 1).to(torch::kInt32);
    int *imgRelativeNumCumsumContiguous = imgRelativeNumCumsum.contiguous().data_ptr<int>();

    // 获取最大相关点数量作为扁平化数组大小
    // Get max relative point count as flattened array size
    int numRelativeMax = torch::max(imgRelativeNumCumsum.select(1, -1).flatten()).item<int>();

    // --- 创建概率权重输出张量 / Create Probabilistic Weight Output Tensors ---
    torch::Tensor imgRelative = torch::full({batchSize, numRelativeMax}, -1, opts_i32);
    int *imgRelativeContiguous = imgRelative.contiguous().data_ptr<int>();

    torch::Tensor imgRelativeBE = torch::full({batchSize, height, width, 2}, -1, opts_i32);
    torch::Tensor imgProbWeightSample = torch::zeros({batchSize, height, width, numSample}, opts_f32);

    int *imgRelativeBEContiguous = imgRelativeBE.contiguous().data_ptr<int>();
    float *imgProbWeightSampleContiguous = imgProbWeightSample.contiguous().data_ptr<float>();

    // --- 启动 calProbWeightKernel / Launch calProbWeightKernel ---
    calProbWeightKernel<<<gridSizeRelative, blockSizeRelative>>>(
        imgRelativeBuffContiguous,
        imgRelativeNumContiguous,
        imgRelativeNumCumsumContiguous,
        probWeightPointsSampleContiguous,
        height, width,
        numPoints, numSample, batchSize,
        MAX_RELATIVE, numRelativeMax,
        imgRelativeContiguous,
        imgRelativeBEContiguous,
        imgProbWeightSampleContiguous);
    CHECK_CUDA_ERROR();

    // ============================================================
    // 返回结果 / Return Results
    // ============================================================
    return std::make_tuple(
        imgSample,           // 渲染图像 (B, H, W, S, 3) / Rendered image
        depthSample,         // 深度图 (B, H, W, S) / Depth map
        triPixelSample,      // 像素三角形索引 (B, H, W, S) / Per-pixel triangle index
        imgWeightSample,     // 重心权重 (B, H, W, S, 3) / Barycentric weights
        imgProbWeightSample, // 概率权重 (B, H, W, S) / Probabilistic weights
        imgRelative,         // 相关点索引 (B, numRelativeMax) / Relative point indices
        imgRelativeBE        // 相关点起止索引 (B, H, W, 2) / Relative point start/end indices
    );
}


// ============================================================
// 反向传播 / Backward Propagation
// ============================================================

/**
 * @brief 概率光栅化反向传播（融合版）/ Backward Pass for Probabilistic Rasterization (Fused)
 *
 * 反向传播流程 / Backward Pipeline:
 *   Phase 1: 数据预处理 -> 确保输入张量连续，获取设备指针
 *            Data Preprocessing -> Ensure contiguous tensors, obtain device pointers
 *   Phase 2: 颜色梯度计算 -> calGradColorPointSampleFusedKernel
 *            Color Gradient Computation -> calGradColorPointSampleFusedKernel
 *   Phase 3: 概率权重梯度计算 -> calGradProbWeightDirectKernel
 *            Probabilistic Weight Gradient Computation -> calGradProbWeightDirectKernel
 *
 * 融合优化 / Fusion Optimization:
 *   两个 kernel 均直接在 GPU 内完成梯度乘法并通过 atomicAdd 累加，
 *   避免中间张量分配，显著提升反向传播效率。
 *   Both kernels perform gradient multiplication directly on GPU and accumulate via atomicAdd,
 *   avoiding intermediate tensor allocation for significantly improved backward pass efficiency.
 */
std::tuple<torch::Tensor, torch::Tensor>
probabilisticRasterizeBackwardCuda(
    const torch::Tensor &triPixelSample,              ///< 像素三角形索引 (B, H, W, S) / Per-pixel triangle index
    const torch::Tensor &triangles,                   ///< 三角形顶点索引 (T, 3) / Triangle vertex indices
    const torch::Tensor &grad_imgRender,              ///< 渲染图像梯度 (B, H, W, 3) / Rendered image gradient
    const torch::Tensor &imgProbWeightSample,         ///< 概率权重 (B, H, W, S) / Probabilistic weights
    const torch::Tensor &imgWeightSample,             ///< 重心权重 (B, H, W, S, 3) / Barycentric weights
    const torch::Tensor &imgRelative,                 ///< 相关点索引 (B, numRelativeMax) / Relative point indices
    const torch::Tensor &imgRelativeBE,               ///< 相关点起止索引 (B, H, W, 2) / Relative point start/end
    const torch::Tensor &grad_imgProbWeightSample,    ///< 概率权重梯度 (B, H*W, S) / Probabilistic weight gradient
    const torch::Tensor &probWeightPointsSample,      ///< 点采样权重 (B, N, S) / Point sampling weights
    const int batchSize, const int numPoints,
    const int numTriangles, const int numSample,
    const int numRelativeMax, const int width, const int height)
{
    // ============================================================
    // Phase 1: 数据预处理 / Data Preprocessing
    // ============================================================

    // --- 设置 CUDA 设备 / Set CUDA Device ---
    torch::Device device = triPixelSample.device();
    if (device.is_cuda()) {
        int deviceIndex = device.index();
        cudaSetDevice(deviceIndex);
    }

    auto opts_f32 = torch::TensorOptions().device(device).dtype(torch::kFloat32);

    // --- 确保输入张量连续并获取指针 ---
    // Ensure input tensors are contiguous and obtain pointers
    const int *triPixelSample_c = triPixelSample.contiguous().data_ptr<int>();
    const int *triangles_c = triangles.contiguous().data_ptr<int>();
    const float *grad_imgRender_c = grad_imgRender.contiguous().data_ptr<float>();
    const float *imgProbWeightSample_c = imgProbWeightSample.contiguous().data_ptr<float>();
    const float *imgWeightSample_c = imgWeightSample.contiguous().data_ptr<float>();
    const int *imgRelative_c = imgRelative.contiguous().data_ptr<int>();
    const int *imgRelativeBE_c = imgRelativeBE.contiguous().data_ptr<int>();
    const float *grad_imgProbWeightSample_c = grad_imgProbWeightSample.contiguous().data_ptr<float>();
    const float *probWeightPointsSample_c = probWeightPointsSample.contiguous().data_ptr<float>();

    cudaDeviceSynchronize();
    CHECK_CUDA_ERROR();

    // --- 创建梯度输出张量 / Create Gradient Output Tensors ---
    torch::Tensor grad_colorPointsSample = torch::zeros({batchSize, numPoints, numSample, 3}, opts_f32);
    torch::Tensor grad_probWeightPointsSample = torch::zeros({batchSize, numPoints, numSample}, opts_f32);

    float *grad_colorPointsSample_c = grad_colorPointsSample.contiguous().data_ptr<float>();
    float *grad_probWeightPointsSample_c = grad_probWeightPointsSample.contiguous().data_ptr<float>();

    // ============================================================
    // Phase 2: 颜色梯度计算 / Color Gradient Computation
    // 功能：根据渲染梯度和重心权重，计算各顶点的颜色梯度
    // Purpose: Compute per-vertex color gradients from render gradients and barycentric weights
    // ============================================================

    dim3 blockK(256);
    dim3 gridColor((height * width + 255) / 256, numSample, batchSize);

    calGradColorPointSampleFusedKernel<<<gridColor, blockK>>>(
        triPixelSample_c, triangles_c,
        grad_imgRender_c, imgProbWeightSample_c, imgWeightSample_c,
        batchSize, height, width, numSample, numPoints,
        grad_colorPointsSample_c);
    CHECK_CUDA_ERROR();

    // ============================================================
    // Phase 3: 概率权重梯度计算 / Probabilistic Weight Gradient Computation
    // 功能：根据概率权重梯度，通过链式法则计算各采样点的权重梯度
    // Purpose: Compute per-sample weight gradients via chain rule from probabilistic weight gradients
    // ============================================================

    dim3 gridProb((height * width + 255) / 256, numSample, batchSize);

    calGradProbWeightDirectKernel<<<gridProb, blockK>>>(
        grad_imgProbWeightSample_c, imgRelative_c, imgRelativeBE_c,
        probWeightPointsSample_c, imgProbWeightSample_c,
        batchSize, height, width, numSample, numRelativeMax, numPoints,
        grad_probWeightPointsSample_c);
    CHECK_CUDA_ERROR();

    // ============================================================
    // 返回梯度结果 / Return Gradient Results
    // ============================================================
    return std::make_tuple(
        grad_probWeightPointsSample,  // 概率权重梯度 (B, N, S) / Probabilistic weight gradients
        grad_colorPointsSample        // 颜色梯度 (B, N, S, 3) / Color gradients
    );
}


// ============================================================
// 误差计算 / Loss Computation
// ============================================================

/**
 * @brief 三角面误差计算 / Triangle Loss Computation
 *
 * 计算流程 / Computation Pipeline:
 *   Phase 1: 数据预处理 -> 确保输入张量连续
 *            Data Preprocessing -> Ensure input tensors are contiguous
 *   Phase 2: 像素范围获取 -> getTriPixelSampleLineRangeKernel
 *            Pixel Range Retrieval -> getTriPixelSampleLineRangeKernel
 *   Phase 3: 误差统计 -> calTriLossKernel
 *            Loss Statistics -> calTriLossKernel
 *
 * 用途 / Purpose:
 *   根据像素误差和像素-三角形对应关系，计算每个三角形的平均误差、
 *   最大误差和最小误差，用于三角面质量评估和自适应优化。
 *   Computes average, maximum, and minimum loss per triangle based on pixel losses
 *   and pixel-triangle assignments, used for triangle quality evaluation and
 *   adaptive optimization.
 */
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
calTriLossCuda(
    const torch::Tensor &lossImgSorted,         ///< 排序后的像素误差 (B, H*W, S) / Sorted per-pixel loss
    const torch::Tensor &triPixelSampleSorted,  ///< 排序后的像素三角形索引 (B, H*W, S) / Sorted per-pixel triangle index
    const int batchSize,                        ///< 批次大小 / Batch size
    const int numTriangles,                     ///< 三角形数量 / Number of triangles
    const int numSample,                        ///< 采样数量 / Number of samples
    const int width,                            ///< 图像宽度 / Image width
    const int height)                           ///< 图像高度 / Image height
{
    // ============================================================
    // Phase 1: 数据预处理 / Data Preprocessing
    // ============================================================

    // --- 设置 CUDA 设备 / Set CUDA Device ---
    torch::Device device = lossImgSorted.device();
    if (device.is_cuda()) {
        int deviceIndex = device.index();
        cudaSetDevice(deviceIndex);
    }

    auto opts_i32 = torch::TensorOptions().device(device).dtype(torch::kInt32);
    auto opts_f32 = torch::TensorOptions().device(device).dtype(torch::kFloat32);

    // --- 确保输入张量连续 / Ensure Input Tensors Are Contiguous ---
    const float *lossImgSortedContiguous = lossImgSorted.contiguous().data_ptr<float>();
    const int *triPixelSampleSortedContiguous = triPixelSampleSorted.contiguous().data_ptr<int>();

    // ============================================================
    // Phase 2: 像素范围获取 / Pixel Range Retrieval
    // 功能：确定每个三角形在排序数组中的像素索引起止范围
    // Purpose: Determine pixel index range per triangle in sorted array
    // ============================================================

    // --- 创建范围输出张量 / Create Range Output Tensor ---
    torch::Tensor triPixelSampleSortedRange = torch::full({batchSize, numTriangles, numSample, 2}, -1, opts_i32);
    int *triPixelSampleSortedRangeContiguous = triPixelSampleSortedRange.contiguous().data_ptr<int>();

    // --- 启动 getTriPixelSampleLineRangeKernel / Launch getTriPixelSampleLineRangeKernel ---
    dim3 gridSize(((width * height) + 1023) / 1024, numSample, batchSize);
    dim3 blockSize(16, 16, 4);

    getTriPixelSampleLineRangeKernel<<<gridSize, blockSize>>>(
        triPixelSampleSortedContiguous,
        batchSize, numSample, numTriangles,
        width, height,
        triPixelSampleSortedRangeContiguous);
    cudaDeviceSynchronize();

    // --- 错误处理：如果 kernel 失败，返回默认值 ---
    // Error handling: return default values if kernel fails
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess)
    {
        std::cout << "CUDA error: " << cudaGetErrorString(error) << std::endl;
        torch::Tensor triLoss = torch::full({batchSize, numTriangles, numSample}, -1.0f, opts_f32);
        torch::Tensor triLossMax = torch::full({batchSize, numTriangles, numSample}, -1.0f, opts_f32);
        torch::Tensor triLossMin = torch::full({batchSize, numTriangles, numSample}, -1.0f, opts_f32);
        return std::make_tuple(triLoss, triLossMax, triLossMin);
    }

    // ============================================================
    // Phase 3: 误差统计 / Loss Statistics
    // 功能：遍历每个三角形的像素范围，计算平均误差、最大误差、最小误差
    // Purpose: Iterate through pixel range per triangle, compute average/max/min loss
    // ============================================================

    // --- 创建误差输出张量 / Create Loss Output Tensors ---
    torch::Tensor triLoss = torch::full({batchSize, numTriangles, numSample}, -1.0f, opts_f32);
    torch::Tensor triLossMax = torch::full({batchSize, numTriangles, numSample}, -1.0f, opts_f32);
    torch::Tensor triLossMin = torch::full({batchSize, numTriangles, numSample}, -1.0f, opts_f32);

    float *triLossContiguous = triLoss.contiguous().data_ptr<float>();
    float *triLossMaxContiguous = triLossMax.contiguous().data_ptr<float>();
    float *triLossMinContiguous = triLossMin.contiguous().data_ptr<float>();

    // --- 启动 calTriLossKernel / Launch calTriLossKernel ---
    dim3 gridSizeTri((numTriangles + 1023) / 1024, numSample, batchSize);
    dim3 blockSizeTri(16, 16, 4);

    calTriLossKernel<<<gridSizeTri, blockSizeTri>>>(
        lossImgSortedContiguous,
        triPixelSampleSortedRangeContiguous,
        batchSize, numTriangles, numSample,
        width, height,
        triLossContiguous,
        triLossMaxContiguous,
        triLossMinContiguous);
    cudaDeviceSynchronize();

    // --- 错误处理 / Error Handling ---
    error = cudaGetLastError();
    if (error != cudaSuccess)
    {
        std::cout << "CUDA error: " << cudaGetErrorString(error) << std::endl;
        torch::Tensor triLoss = torch::full({batchSize, numTriangles, numSample}, -1.0f, opts_f32);
        torch::Tensor triLossMax = torch::full({batchSize, numTriangles, numSample}, -1.0f, opts_f32);
        torch::Tensor triLossMin = torch::full({batchSize, numTriangles, numSample}, -1.0f, opts_f32);
        return std::make_tuple(triLoss, triLossMax, triLossMin);
    }

    // ============================================================
    // 返回误差结果 / Return Loss Results
    // ============================================================
    return std::make_tuple(
        triLoss,      // 三角形平均误差 (B, T, S) / Triangle average loss
        triLossMax,   // 三角形最大误差 (B, T, S) / Triangle maximum loss
        triLossMin    // 三角形最小误差 (B, T, S) / Triangle minimum loss
    );
}