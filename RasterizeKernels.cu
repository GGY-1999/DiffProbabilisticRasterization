/**
 * @file RasterizeKernels.cu
 * @brief 概率光栅化 CUDA Kernel 实现 / Probabilistic Rasterization CUDA Kernel Implementations
 *
 * 功能概述 / Overview:
 *   实现所有用于概率光栅化的 CUDA __global__ 函数，包括：
 *   - 前向渲染：预处理、瓦片分配、光栅化、概率权重计算
 *   - 反向传播：颜色梯度、概率权重梯度（融合 kernel 设计）
 *   - 误差计算：三角面误差统计
 *
 *   Implements all CUDA __global__ functions for probabilistic rasterization:
 *   - Forward rendering: preprocessing, tile assignment, rasterization, probabilistic weights
 *   - Backward propagation: color gradients, probabilistic weight gradients (fused kernel design)
 *   - Loss computation: triangle loss statistics
 *
 * 算法核心 / Core Algorithm:
 *   1. 将三角形分配到 16x16 像素的瓦片中（类似 Gaussian Splatting 的 tile-based 策略）
 *      Assign triangles to 16x16 pixel tiles (tile-based strategy similar to Gaussian Splatting)
 *   2. 使用边函数（Edge Function）判断像素是否在三角形内
 *      Use edge functions to test point-in-triangle
 *   3. 通过深度测试（Z-buffer）确定最近三角形
 *      Determine closest triangle via depth testing (Z-buffer)
 *   4. 基于采样点的概率分布计算像素权重
 *      Compute pixel weights based on probabilistic distribution of sampled points
 */

#include "RasterizeKernels.cuh"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

// ============================================================
// 常量定义 / Constant Definitions
// ============================================================
constexpr float INF_DEPTH = 1e10f;           ///< 初始深度缓冲值 / Initial depth buffer value
constexpr float INSIDE_TRI_THRESH = 1e-6f;   ///< 三角形内部判定阈值 / Triangle inside threshold
constexpr float DEGENERATE_TRI_THRESH = 1e-30f; ///< 退化三角形判定阈值 / Degenerate triangle threshold
constexpr float PROB_WEIGHT_EPS = 1e-12f;    ///< 概率权重极小值保护 / Probabilistic weight epsilon

// ============================================================
// 前向渲染 Kernel / Forward Rendering Kernels
// ============================================================

/**
 * @brief 预处理 Kernel：计算三角形覆盖瓦片数量和投影范围
 *        Preprocess Kernel: Compute triangle tile coverage count and projection bounds
 *
 * 算法流程 / Algorithm:
 *   1. 获取三角形三个顶点的相机坐标
 *      Get camera coordinates of three triangle vertices
 *   2. 检查三角形是否完全在相机前方（z < 0）
 *      Check if triangle is fully in front of camera (z < 0)
 *   3. 将顶点投影到归一化图像坐标
 *      Project vertices to normalized image coordinates
 *   4. 计算投影边界框覆盖的瓦片数量
 *      Compute number of tiles covered by projection bounding box
 */
__global__ void preprocessKernel(
    const float *__restrict__ pointsCamSample,
    const int *__restrict__ triangles,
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
    int *__restrict__ numCovered,
    float *__restrict__ rangeProjectCovered)
{
    // --- 线程索引计算 / Thread Index Calculation ---
    int idxBatch = blockIdx.z;     // 批次索引 / Batch index
    int idxSample = blockIdx.y;    // 采样索引 / Sample index
    int idxTriangular = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.y * blockDim.x +
                        blockIdx.x * (blockDim.x * blockDim.y * blockDim.z); // 三角面索引 / Triangle index

    // --- 边界检查 / Boundary Check ---
    if (idxSample >= numSample || idxTriangular >= numTriangles || idxBatch >= batchSize)
        return;

    // --- 顶点索引提取 / Vertex Index Extraction ---
    int idxPointA = triangles[idxTriangular * 3 + 0];
    int idxPointB = triangles[idxTriangular * 3 + 1];
    int idxPointC = triangles[idxTriangular * 3 + 2];

    // --- 顶点相机坐标提取 / Vertex Camera Coordinate Extraction ---
    // 内存布局: [batch][point][sample][xyz]
    int baseOffsetA = idxBatch * numPoints * numSample * 3 + idxPointA * numSample * 3 + idxSample * 3;
    int baseOffsetB = idxBatch * numPoints * numSample * 3 + idxPointB * numSample * 3 + idxSample * 3;
    int baseOffsetC = idxBatch * numPoints * numSample * 3 + idxPointC * numSample * 3 + idxSample * 3;

    float xA = pointsCamSample[baseOffsetA + 0];
    float yA = pointsCamSample[baseOffsetA + 1];
    float zA = pointsCamSample[baseOffsetA + 2];
    float xB = pointsCamSample[baseOffsetB + 0];
    float yB = pointsCamSample[baseOffsetB + 1];
    float zB = pointsCamSample[baseOffsetB + 2];
    float xC = pointsCamSample[baseOffsetC + 0];
    float yC = pointsCamSample[baseOffsetC + 1];
    float zC = pointsCamSample[baseOffsetC + 2];

    // --- 相机前方检查 / Front-of-Camera Check ---
    // 相机坐标系中，z < 0 表示在相机前方
    // In camera coordinates, z < 0 means in front of the camera
    if (zA > 0 || zB > 0 || zC > 0)
        return;

    // --- 投影到归一化图像坐标 / Project to Normalized Image Coordinates ---
    // 注意：y 轴取负号是因为相机坐标系 y 向上，图像坐标系 u 向下
    // Note: y-axis is negated because camera y is up while image u is down
    float uProjectMax = (-min(yA / (-zA), min(yB / (-zB), yC / (-zC))) * fy + cy) / height;
    float uProjectMin = (-max(yA / (-zA), max(yB / (-zB), yC / (-zC))) * fy + cy) / height;
    float vProjectMin = (min(xA / (-zA), min(xB / (-zB), xC / (-zC))) * fx + cx) / width;
    float vProjectMax = (max(xA / (-zA), max(xB / (-zB), xC / (-zC))) * fx + cx) / width;

    // --- 写入投影范围 / Write Projection Bounds ---
    int rangeBase = idxBatch * numTriangles * numSample * 4 + idxTriangular * numSample * 4 + idxSample * 4;
    rangeProjectCovered[rangeBase + 0] = uProjectMin;
    rangeProjectCovered[rangeBase + 1] = uProjectMax;
    rangeProjectCovered[rangeBase + 2] = vProjectMin;
    rangeProjectCovered[rangeBase + 3] = vProjectMax;

    // --- 视锥裁剪 / View Frustum Culling ---
    // 投影范围完全在视口外则跳过
    // Skip if projection is completely outside the viewport
    if (vProjectMin > 1 || vProjectMax < 0 || uProjectMin > 1 || uProjectMax < 0)
        return;

    // --- 计算覆盖瓦片数量 / Compute Covered Tile Count ---
    int uMax = min((int)(height / BLOCK_U), (int)(uProjectMax * height / BLOCK_U)) + 1;
    int uMin = max((int)0, (int)(uProjectMin * height / BLOCK_U));
    int vMax = min((int)(width / BLOCK_V), (int)(vProjectMax * width / BLOCK_V)) + 1;
    int vMin = max((int)0, (int)(vProjectMin * width / BLOCK_V));

    int num = (uMax - uMin) * (vMax - vMin);

    // --- 写入覆盖数量 / Write Coverage Count ---
    numCovered[idxBatch * numTriangles * numSample + idxTriangular * numSample + idxSample] = num;
}

/**
 * @brief 瓦片-三角形映射生成 Kernel
 *        Tile-Triangle Mapping Generation Kernel
 *
 * 算法流程 / Algorithm:
 *   1. 根据投影范围计算瓦片边界
 *      Compute tile bounds from projection range
 *   2. 遍历覆盖的瓦片，生成编码键值 (tileIdx << 32) | triIdx
 *      Iterate over covered tiles, generate encoded keys
 *   3. 使用 cumsum 预计算的起始索引确定写入位置
 *      Use precomputed start indices from cumsum for write positions
 */
__global__ void setTileTrianglesKernel(
    const int *__restrict__ numCovered,
    const float *__restrict__ rangeProjectCovered,
    const int *__restrict__ idxTriTileTri,
    const int width,
    const int height,
    const int batchSize,
    const int numTileTriALL,
    const int numPoints,
    const int numTriangles,
    const int numSample,
    int64_t *__restrict__ tileTriangles)
{
    // --- 线程索引计算 / Thread Index Calculation ---
    uint32_t idxBatch = blockIdx.z;
    uint32_t idxSample = blockIdx.y;
    uint32_t idxTriangular = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.y * blockDim.x +
                             blockIdx.x * (blockDim.x * blockDim.y * blockDim.z);

    // --- 边界检查 / Boundary Check ---
    if (idxSample >= numSample || idxTriangular >= numTriangles || idxBatch >= batchSize)
        return;

    // --- 跳过无覆盖的三角形 / Skip Triangles with No Coverage ---
    int num = numCovered[idxBatch * numTriangles * numSample + idxTriangular * numSample + idxSample];
    if (num == 0)
        return;

    // --- 提取投影范围 / Extract Projection Bounds ---
    int rangeBase = idxBatch * numTriangles * numSample * 4 + idxTriangular * numSample * 4 + idxSample * 4;
    float uProjectMin = rangeProjectCovered[rangeBase + 0];
    float uProjectMax = rangeProjectCovered[rangeBase + 1];
    float vProjectMin = rangeProjectCovered[rangeBase + 2];
    float vProjectMax = rangeProjectCovered[rangeBase + 3];

    // --- 计算瓦片边界 / Compute Tile Bounds ---
    int uMax = min((int)(height / BLOCK_U), (int)(uProjectMax * height / BLOCK_U)) + 1;
    int uMin = max((int)0, (int)(uProjectMin * height / BLOCK_U));
    int vMax = min((int)(width / BLOCK_V), (int)(vProjectMax * width / BLOCK_V)) + 1;
    int vMin = max((int)0, (int)(vProjectMin * width / BLOCK_V));

    // --- 获取写入起始索引 / Get Write Start Index ---
    // 通过前一个三角形的 cumsum 值确定当前三角形的起始位置
    // Determine start position via cumsum value of previous triangle
    int idxbegin = 0;
    if (idxTriangular > 0)
    {
        idxbegin = idxTriTileTri[idxBatch * numTriangles * numSample + (idxTriangular - 1) * numSample + idxSample];
    }

    // --- 生成瓦片-三角形编码键值 / Generate Tile-Triangle Encoded Keys ---
    // 键值格式: 高32位 = 瓦片索引, 低32位 = 三角形索引
    // Key format: high 32 bits = tile index, low 32 bits = triangle index
    int index = 0;
    for (int idxu = uMin; idxu < uMax; idxu++)
    {
        for (int idxv = vMin; idxv < vMax; idxv++)
        {
            int64_t idxTileTri = idxu * (width / BLOCK_V + 1) + idxv; // 瓦片索引 / Tile index
            idxTileTri <<= 32;                                        // 移到高32位 / Shift to high 32 bits
            idxTileTri |= idxTriangular;                              // 合并三角形索引 / Merge triangle index

            tileTriangles[idxBatch * numTileTriALL * numSample + (idxbegin + index) * numSample + idxSample] = idxTileTri;
            index++;
        }
    }
}

/**
 * @brief 瓦片三角形范围计算 Kernel
 *        Tile Triangle Range Computation Kernel
 *
 * 算法流程 / Algorithm:
 *   1. 解码键值，提取瓦片索引和三角形索引
 *      Decode keys to extract tile index and triangle index
 *   2. 遍历排序后的映射表，检测瓦片边界变化
 *      Iterate through sorted mapping table, detect tile boundary changes
 *   3. 记录每个瓦片的三角形索引起止范围
 *      Record start/end triangle index range for each tile
 */
__global__ void getTileTriRangeKernel(
    const int64_t *__restrict__ tileTriangles,
    const int width,
    const int height,
    const int batchSize,
    const int numTileTriALL,
    const int numSample,
    int *__restrict__ tileTriRange,
    int *__restrict__ triIndex)
{
    // --- 线程索引计算 / Thread Index Calculation ---
    uint32_t idxBatch = blockIdx.z;
    uint32_t idxSample = blockIdx.y;
    uint32_t idxTileTri = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.y * blockDim.x +
                          blockIdx.x * (blockDim.x * blockDim.y * blockDim.z);

    // --- 边界检查 / Boundary Check ---
    if (idxSample >= numSample || idxTileTri >= numTileTriALL || idxBatch >= batchSize)
        return;

    // --- 读取并检查键值 / Read and Check Key ---
    int64_t tileTriKey = tileTriangles[idxBatch * numTileTriALL * numSample + idxTileTri * numSample + idxSample];
    if (tileTriKey == -1)
    {
        triIndex[idxBatch * numTileTriALL * numSample + idxTileTri * numSample + idxSample] = -1;
        return;
    }

    // --- 解码键值 / Decode Key ---
    int idxTile = tileTriKey >> 32;           // 高32位：瓦片索引 / High 32 bits: tile index
    int idxTri = tileTriKey & 0xffffffff;     // 低32位：三角形索引 / Low 32 bits: triangle index

    // --- 瓦片索引合法性检查 / Tile Index Validity Check ---
    if (idxTile >= (width / BLOCK_V + 1) * (height / BLOCK_U + 1))
    {
        triIndex[idxBatch * numTileTriALL * numSample + idxTileTri * numSample + idxSample] = -1;
        return;
    }

    // --- 写入三角形索引 / Write Triangle Index ---
    triIndex[idxBatch * numTileTriALL * numSample + idxTileTri * numSample + idxSample] = idxTri;

    // --- 计算瓦片范围 / Compute Tile Ranges ---
    int rangeBase = idxBatch * (width / BLOCK_V + 1) * (height / BLOCK_U + 1) * numSample * 2;

    if (idxTileTri == 0)
    {
        // 第一个有效条目：设置瓦片起点
        // First valid entry: set tile start
        if (tileTriKey != -1)
        {
            tileTriRange[rangeBase + idxTile * numSample * 2 + idxSample * 2 + 0] = idxTileTri;
        }
    }
    else
    {
        // 与前一个条目比较，检测瓦片切换
        // Compare with previous entry to detect tile transition
        int64_t tileTriKeyPre = tileTriangles[idxBatch * numTileTriALL * numSample + (idxTileTri - 1) * numSample + idxSample];
        int idxTilePre = tileTriKeyPre >> 32;

        if (idxTilePre != idxTile)
        {
            // 瓦片切换：设置当前瓦片起点和前一个瓦片终点
            // Tile transition: set current tile start and previous tile end
            tileTriRange[rangeBase + idxTile * numSample * 2 + idxSample * 2 + 0] = idxTileTri;
            if (tileTriKeyPre != -1)
                tileTriRange[rangeBase + idxTilePre * numSample * 2 + idxSample * 2 + 1] = idxTileTri;
        }
    }

    // --- 处理最后一个条目 / Handle Last Entry ---
    if (idxTileTri == numTileTriALL - 1)
    {
        if (tileTriKey != -1)
        {
            tileTriRange[rangeBase + idxTile * numSample * 2 + idxSample * 2 + 1] = idxTileTri + 1;
        }
    }
}

/**
 * @brief 渲染 Kernel：执行三角形光栅化和深度测试
 *        Render Kernel: Perform triangle rasterization and depth testing
 *
 * 算法流程 / Algorithm:
 *   1. 从全局内存批量加载三角形数据到共享内存
 *      Batch load triangle data from global memory to shared memory
 *   2. 预计算边函数系数和逆深度（由 channel 0 线程执行）
 *      Precompute edge function coefficients and inverse depth (by channel 0 threads)
 *   3. 对瓦片内每个像素，使用边函数判断点是否在三角形内
 *      For each pixel in tile, use edge functions to test point-in-triangle
 *   4. 执行深度测试，记录最近三角形的颜色和重心权重
 *      Perform depth test, record closest triangle color and barycentric weights
 *
 * 共享内存优化 / Shared Memory Optimization:
 *   使用 BLOCK_SIZE 大小的共享内存缓存三角形数据，三个通道协同工作：
 *   - Channel 0: 提取三角形索引和 x 坐标
 *   - Channel 1: 提取 y 坐标
 *   - Channel 2: 提取 z 坐标
 *   Uses BLOCK_SIZE shared memory to cache triangle data, three channels cooperate:
 *   - Channel 0: Extract triangle index and x coordinate
 *   - Channel 1: Extract y coordinate
 *   - Channel 2: Extract z coordinate
 */
__global__ void renderKernel(
    const int *__restrict__ tileTriRange,
    const int *__restrict__ triIndex,
    const float *__restrict__ pointsCamSample,
    const int *__restrict__ triangles,
    const float *__restrict__ colorPoints,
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
    float *__restrict__ imgSample,
    float *__restrict__ depthSample,
    int *__restrict__ triPixelSample,
    float *__restrict__ imgWeightSample)
{
    auto block = cg::this_thread_block();

    // --- 线程索引计算 / Thread Index Calculation ---
    int idxChannel = threadIdx.z;    // 颜色通道索引 / Color channel index
    int idxTile = blockIdx.x;        // 瓦片索引 / Tile index
    int idxBatch = blockIdx.z;       // 批次索引 / Batch index
    int idxSample = blockIdx.y;      // 采样索引 / Sample index

    // --- 瓦片内像素坐标 / Pixel Coordinates Within Tile ---
    int idxPixInTileU = threadIdx.x;
    int idxPixInTileV = threadIdx.y;
    int idxPixInTile = idxPixInTileU * (BLOCK_U) + idxPixInTileV;

    // --- 全局像素坐标 / Global Pixel Coordinates ---
    int idxU = idxTile / (width / BLOCK_V + 1);
    int idxV = idxTile % (width / BLOCK_V + 1);
    int idxPixU = idxU * BLOCK_U + idxPixInTileU;
    int idxPixV = idxV * BLOCK_V + idxPixInTileV;

    // --- 获取当前瓦片的三角形范围 / Get Triangle Range for Current Tile ---
    int rangeBase = idxBatch * (width / BLOCK_V + 1) * (height / BLOCK_U + 1) * numSample * 2;
    int idxTriBegin = tileTriRange[rangeBase + idxTile * numSample * 2 + idxSample * 2 + 0];
    int idxTriEnd = tileTriRange[rangeBase + idxTile * numSample * 2 + idxSample * 2 + 1];

    // --- 屏幕内检查 / Inside-Screen Check ---
    // 屏幕外的线程依然参与数据抓取，但不写入结果
    // Out-of-screen threads still participate in data fetching but don't write results
    bool inside = idxPixU < height && idxPixV < width;

    // --- 三角形数量计算 / Triangle Count Calculation ---
    int numTriInTile = idxTriEnd - idxTriBegin;
    int countFor = numTriInTile;

    // ============================================================
    // 共享内存声明 / Shared Memory Declaration
    // 三个颜色通道协同加载数据，每个通道负责一个分量
    // Three color channels cooperate to load data, each handles one component
    // ============================================================
    __shared__ int idxTriShare[BLOCK_SIZE];
    __shared__ float colorAShare[BLOCK_SIZE * 3];
    __shared__ float colorBShare[BLOCK_SIZE * 3];
    __shared__ float colorCShare[BLOCK_SIZE * 3];
    __shared__ float coordAShare[BLOCK_SIZE * 3];
    __shared__ float coordBShare[BLOCK_SIZE * 3];
    __shared__ float coordCShare[BLOCK_SIZE * 3];

    // --- 预计算数据存储 / Precomputation Data Storage ---
    __shared__ float edge0U_share[BLOCK_SIZE];
    __shared__ float edge0V_share[BLOCK_SIZE];
    __shared__ float edge1U_share[BLOCK_SIZE];
    __shared__ float edge1V_share[BLOCK_SIZE];
    __shared__ float invM_share[BLOCK_SIZE];
    __shared__ float uC_share[BLOCK_SIZE];
    __shared__ float vC_share[BLOCK_SIZE];
    __shared__ float invZA_share[BLOCK_SIZE];
    __shared__ float invZB_share[BLOCK_SIZE];
    __shared__ float invZC_share[BLOCK_SIZE];

    // --- 像素级渲染状态 / Per-Pixel Rendering State ---
    float zbuffer = INF_DEPTH;       // 深度缓冲 / Depth buffer
    float zPixel = 0;                // 最终深度 / Final depth
    float colorPixChannel = 0;       // 像素颜色分量 / Pixel color component
    float weightChannel = 0;         // 重心权重分量 / Barycentric weight component
    int idxTriPix = -1;              // 命中三角形索引 / Hit triangle index

    // ============================================================
    // 主渲染循环：批量处理三角形
    // Main Rendering Loop: Process Triangles in Batches
    // ============================================================
    for (int i = 0; i < numTriInTile; i += BLOCK_SIZE, countFor -= BLOCK_SIZE)
    {
        // --- 同步：确保上一批数据处理完成 / Sync: Ensure previous batch processing is complete ---
        block.sync();

        // --- 阶段 1: 从全局内存加载三角形数据到共享内存 ---
        // Phase 1: Load triangle data from global memory to shared memory
        if ((idxPixInTile + i) < numTriInTile)
        {
            int idxTri = triIndex[idxBatch * numTileTriALL * numSample + (idxTriBegin + idxPixInTile + i) * numSample + idxSample];
            int idxPointA = triangles[idxTri * 3 + 0];
            int idxPointB = triangles[idxTri * 3 + 1];
            int idxPointC = triangles[idxTri * 3 + 2];

            // Channel 0 提取三角形索引
            // Channel 0 extracts triangle index
            if (idxChannel == 0)
            {
                idxTriShare[idxPixInTile] = idxTri;
            }

            // 每个通道提取一个坐标分量
            // Each channel extracts one coordinate component
            int coordBaseA = idxBatch * numPoints * numSample * 3 + idxPointA * numSample * 3 + idxSample * 3;
            int coordBaseB = idxBatch * numPoints * numSample * 3 + idxPointB * numSample * 3 + idxSample * 3;
            int coordBaseC = idxBatch * numPoints * numSample * 3 + idxPointC * numSample * 3 + idxSample * 3;

            coordAShare[idxPixInTile * 3 + idxChannel] = pointsCamSample[coordBaseA + idxChannel];
            coordBShare[idxPixInTile * 3 + idxChannel] = pointsCamSample[coordBaseB + idxChannel];
            coordCShare[idxPixInTile * 3 + idxChannel] = pointsCamSample[coordBaseC + idxChannel];

            // 每个通道提取一个颜色分量 (per-sample color: B,N,S,3)
            // Each channel extracts one color component (per-sample color: B,N,S,3)
            int colorBaseA = idxBatch * numPoints * numSample * 3 + idxPointA * numSample * 3 + idxSample * 3;
            int colorBaseB = idxBatch * numPoints * numSample * 3 + idxPointB * numSample * 3 + idxSample * 3;
            int colorBaseC = idxBatch * numPoints * numSample * 3 + idxPointC * numSample * 3 + idxSample * 3;

            colorAShare[idxPixInTile * 3 + idxChannel] = colorPoints[colorBaseA + idxChannel];
            colorBShare[idxPixInTile * 3 + idxChannel] = colorPoints[colorBaseB + idxChannel];
            colorCShare[idxPixInTile * 3 + idxChannel] = colorPoints[colorBaseC + idxChannel];
        }

        // --- 同步：确保共享内存数据加载完成 / Sync: Ensure shared memory data loading is complete ---
        block.sync();

        // --- 阶段 2: 预计算边函数系数和逆深度 ---
        // Phase 2: Precompute edge function coefficients and inverse depth
        // 仅由 channel 0 执行，减少冗余计算
        // Executed only by channel 0 to reduce redundant computation
        if (idxChannel == 0 && (idxPixInTile + i) < numTriInTile)
        {
            int j = idxPixInTile;

            // 计算逆深度 / Compute inverse depth
            float invZA = 1.0f / (-coordAShare[j * 3 + 2]);
            float invZB = 1.0f / (-coordBShare[j * 3 + 2]);
            float invZC = 1.0f / (-coordCShare[j * 3 + 2]);

            // 投影到图像坐标 / Project to image coordinates
            float uA = -coordAShare[j * 3 + 1] * invZA * fy + cy;
            float vA =  coordAShare[j * 3 + 0] * invZA * fx + cx;
            float uB = -coordBShare[j * 3 + 1] * invZB * fy + cy;
            float vB =  coordBShare[j * 3 + 0] * invZB * fx + cx;
            float uC = -coordCShare[j * 3 + 1] * invZC * fy + cy;
            float vC =  coordCShare[j * 3 + 0] * invZC * fx + cx;

            // 边函数系数 / Edge function coefficients
            // 边函数: E(P) = (vB-vC)(u-uC) + (uC-uB)(v-vC)
            // Edge function: E(P) = (vB-vC)(u-uC) + (uC-uB)(v-vC)
            float e0u = vB - vC;
            float e0v = uC - uB;
            float e1u = vC - vA;
            float e1v = uA - uC;
            float M = e0u * e1v - e0v * e1u; // 三角形面积的2倍 / 2x triangle area

            // 写入共享内存 / Write to shared memory
            edge0U_share[j] = e0u;
            edge0V_share[j] = e0v;
            edge1U_share[j] = e1u;
            edge1V_share[j] = e1v;
            invM_share[j]   = (fabsf(M) < DEGENERATE_TRI_THRESH) ? 0.0f : (1.0f / M);
            uC_share[j]     = uC;
            vC_share[j]     = vC;
            invZA_share[j]  = invZA;
            invZB_share[j]  = invZB;
            invZC_share[j]  = invZC;
        }

        // --- 同步：确保预计算完成 / Sync: Ensure precomputation is complete ---
        block.sync();

        // --- 阶段 3: 点-三角形包含性测试和深度测试 ---
        // Phase 3: Point-in-triangle test and depth test
        for (int j = 0; inside && j < min(BLOCK_SIZE, countFor); j++)
        {
            // 计算像素相对于顶点C的偏移
            // Compute pixel offset relative to vertex C
            float du = ((float)idxPixU + 0.5f) - uC_share[j];
            float dv = ((float)idxPixV + 0.5f) - vC_share[j];

            // 计算重心坐标 / Compute barycentric coordinates
            float alpha = (edge0U_share[j] * du + edge0V_share[j] * dv) * invM_share[j];
            float beta  = (edge1U_share[j] * du + edge1V_share[j] * dv) * invM_share[j];
            float gamma = 1.0f - alpha - beta;

            // --- 点-三角形包含性测试 / Point-in-Triangle Test ---
            if (alpha >= INSIDE_TRI_THRESH && beta >= INSIDE_TRI_THRESH && gamma >= INSIDE_TRI_THRESH)
            {
                // --- 逆深度插值 / Inverse Depth Interpolation ---
                float z = 1.0f / (alpha * invZA_share[j] + beta * invZB_share[j] + gamma * invZC_share[j]);

                // --- 深度测试 / Depth Test ---
                if (z < zbuffer)
                {
                    zbuffer = z;
                    zPixel = z;

                    // --- 颜色插值 / Color Interpolation ---
                    colorPixChannel = alpha * colorAShare[j * 3 + idxChannel] +
                                      beta * colorBShare[j * 3 + idxChannel] +
                                      gamma * colorCShare[j * 3 + idxChannel];
                    idxTriPix = idxTriShare[j];

                    // --- 记录重心权重 / Record Barycentric Weights ---
                    if (idxChannel == 0)
                    {
                        weightChannel = alpha;
                    }
                    else if (idxChannel == 1)
                    {
                        weightChannel = beta;
                    }
                    else if (idxChannel == 2)
                    {
                        weightChannel = gamma;
                    }
                    else
                    {
                        printf("error!! idxChannel = %d\n", idxChannel);
                    }
                }
            }
            else
            {
                continue;
            }
        }
    }

    // ============================================================
    // 写入渲染结果 / Write Rendering Results
    // ============================================================
    if (inside)
    {
        int pixelBase = idxBatch * height * width * numSample * 3 + (idxPixU * width + idxPixV) * numSample * 3 + idxSample * 3;
        int depthBase = idxBatch * height * width * numSample + (idxPixU * width + idxPixV) * numSample + idxSample;

        // 写入颜色和权重
        // Write color and weight
        imgSample[pixelBase + idxChannel] = colorPixChannel;
        imgWeightSample[pixelBase + idxChannel] = weightChannel;

        // Channel 0 写入深度和三角形索引
        // Channel 0 writes depth and triangle index
        if (idxChannel == 0)
        {
            depthSample[depthBase] = zPixel;
            triPixelSample[depthBase] = idxTriPix;
        }
    }
}

/**
 * @brief 相关点数量统计 Kernel
 *        Relative Points Count Kernel
 *
 * 算法流程 / Algorithm:
 *   1. 遍历像素在所有采样中命中的三角形
 *      Iterate through triangles hit by pixel across all samples
 *   2. 收集三角形的三个顶点索引，去重
 *      Collect three vertex indices of each triangle, deduplicate
 *   3. 将去重后的顶点索引写入缓冲区
 *      Write deduplicated vertex indices to buffer
 *
 * 用途 / Purpose:
 *   为后续概率权重计算提供相关点列表，避免重复计算相同点的权重
 *   Provides relative point list for subsequent probabilistic weight computation,
 *   avoiding redundant weight calculation for the same points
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
)
{
    // --- 线程索引计算 / Thread Index Calculation ---
    int idxBatch = blockIdx.z;
    int idxPixelLine = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.y * blockDim.x +
                          blockIdx.x * (blockDim.x * blockDim.y * blockDim.z);

    // --- 边界检查 / Boundary Check ---
    if (idxPixelLine >= height * width || idxBatch >= batchSize)
        return;

    // --- 相关点收集和去重 / Relative Point Collection and Deduplication ---
    int NumRelative = 0;
    int relativeSet[MAX_RELATIVE];

    // 遍历所有采样（跳过第0个采样，因为它是中心点）
    // Iterate through all samples (skip sample 0 as it's the center point)
    for (int i = 1; i < numSample; i++)
    {
        int idxTri = triPixelSample[idxBatch * height * width * numSample + idxPixelLine * numSample + i];

        // 跳过未命中三角形的像素
        // Skip pixels that didn't hit any triangle
        if (idxTri != -1)
        {
            if (idxTri < numTriangles)
            {
                // 提取三角形顶点索引
                // Extract triangle vertex indices
                int idxPointA = triangles[idxTri * 3 + 0];
                int idxPointB = triangles[idxTri * 3 + 1];
                int idxPointC = triangles[idxTri * 3 + 2];

                // 检查顶点是否已存在于相关点集合中
                // Check if vertices already exist in relative point set
                bool flagInA = false;
                bool flagInB = false;
                bool flagInC = false;

                for (int j = 0; j < NumRelative; j++)
                {
                    int idxRelativeJ = relativeSet[j];
                    if (idxRelativeJ == idxPointA) flagInA = true;
                    else if (idxRelativeJ == idxPointB) flagInB = true;
                    else if (idxRelativeJ == idxPointC) flagInC = true;
                }

                // 添加不重复的顶点
                // Add non-duplicate vertices
                if (!flagInA)
                {
                    relativeSet[NumRelative] = idxPointA;
                    NumRelative++;
                }
                if (!flagInB)
                {
                    relativeSet[NumRelative] = idxPointB;
                    NumRelative++;
                }
                if (!flagInC)
                {
                    relativeSet[NumRelative] = idxPointC;
                    NumRelative++;
                }
            }
            else
            {
                printf("error!! idxTri = %d\n", idxTri);
            }
        }
    }

    // --- 安全检查 / Safety Check ---
    if (NumRelative > MAX_RELATIVE)
    {
        printf("error!getRelativeNum! NumRelative = %d, idxPixelLine = %d\n", NumRelative, idxPixelLine);
    }

    // --- 写入结果 / Write Results ---
    for (int j = 0; j < NumRelative; j++)
    {
        imgRelativeBuff[idxBatch * height * width * numBuff + idxPixelLine * numBuff + j] = relativeSet[j];
    }
    imgRelativeNum[idxBatch * height * width + idxPixelLine] = NumRelative;
}

/**
 * @brief 概率权重计算 Kernel
 *        Probabilistic Weight Computation Kernel
 *
 * 算法流程 / Algorithm:
 *   1. 获取当前像素的相关点列表
 *      Get relative point list for current pixel
 *   2. 记录相关点在扁平化数组中的起止位置（BE = Begin/End）
 *      Record start/end positions of relative points in flattened array
 *   3. 对每个采样，计算所有相关点的概率权重乘积
 *      For each sample, compute product of probabilistic weights of all relative points
 *
 * 数学原理 / Mathematical Basis:
 *   像素概率权重 = ∏(相关点的采样权重)
 *   Pixel probabilistic weight = ∏(sampling weights of relative points)
 *   这基于独立性假设：各采样点的概率分布相互独立
 *   This is based on independence assumption: probability distributions of sampled points are independent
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
    float* __restrict__ imgProbWeightSample)
{
    // --- 线程索引计算 / Thread Index Calculation ---
    int idxBatch = blockIdx.z;
    int idxPixelLine = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.y * blockDim.x +
                          blockIdx.x * (blockDim.x * blockDim.y * blockDim.z);

    // --- 边界检查 / Boundary Check ---
    if (idxPixelLine >= height * width || idxBatch >= batchSize)
        return;

    // --- 像素坐标转换 / Pixel Coordinate Conversion ---
    int u = idxPixelLine / width;
    int v = idxPixelLine % width;

    // --- 获取相关点数量 / Get Relative Point Count ---
    int numRelative = imgRelativeNum[idxBatch * height * width + idxPixelLine];

    // --- 无相关点的情况：权重设为1.0 ---
    // No relative points case: set weight to 1.0
    if (numRelative == 0)
    {
        for (int j = 1; j < numSample; j++)
        {
            imgProbWeightSample[idxBatch * height * width * numSample + (u * width + v) * numSample + j] = 1.0f;
        }
        return;
    }

    // --- 计算相关点在扁平化数组中的起止位置 ---
    // Compute start/end positions of relative points in flattened array
    int idxRelativeBegin = 0;
    int idxRelativeEnd = 0;
    int idxRelativeList[MAX_RELATIVE] = {0};

    if (idxPixelLine > 0)
    {
        idxRelativeBegin = imgRelativeNumCumsum[idxBatch * height * width + idxPixelLine - 1];
    }
    idxRelativeEnd = imgRelativeNumCumsum[idxBatch * height * width + idxPixelLine];

    // --- 一致性检查 / Consistency Check ---
    if (numRelative != (idxRelativeEnd - idxRelativeBegin))
    {
        printf("error!calProbWeight! numRelative = %d, idxRelativeEnd = %d, idxRelativeBegin = %d\n",
               numRelative, idxRelativeEnd, idxRelativeBegin);
    }

    // --- 写入起止位置 / Write Start/End Positions ---
    imgRelativeBE[idxBatch * height * width * 2 + (u * width + v) * 2 + 0] = idxRelativeBegin;
    imgRelativeBE[idxBatch * height * width * 2 + (u * width + v) * 2 + 1] = idxRelativeEnd;

    // --- 复制相关点索引到扁平化数组 ---
    // Copy relative point indices to flattened array
    for (int i = 0; i < numRelative; i++)
    {
        int idxRelativePoints = imgRelativeBuff[idxBatch * height * width * numBuff + idxPixelLine * numBuff + i];

        // --- 合法性检查 / Validity Check ---
        if (idxRelativePoints >= numPoints || idxRelativePoints < 0)
        {
            printf("error!calProbWeight! idxRelativePoints = %d\n", idxRelativePoints);
        }

        imgRelative[idxBatch * numRelativeMax + idxRelativeBegin + i] = idxRelativePoints;
        idxRelativeList[i] = idxRelativePoints;
    }

    // --- 计算概率权重乘积 / Compute Probabilistic Weight Product ---
    // 对每个采样，将所有相关点的权重相乘
    // For each sample, multiply weights of all relative points
    for (int j = 1; j < numSample; j++)
    {
        float probWeight = 1.0f;
        for (int i = 0; i < numRelative; i++)
        {
            probWeight *= probWeightPointsSample[idxBatch * numPoints * numSample + idxRelativeList[i] * numSample + j];
        }
        imgProbWeightSample[idxBatch * height * width * numSample + (u * width + v) * numSample + j] = probWeight;
    }
}


// ============================================================
// 反向传播 Kernel / Backward Propagation Kernels
// ============================================================

/**
 * @brief 融合颜色梯度计算 Kernel
 *        Fused Color Gradient Computation Kernel
 *
 * 算法流程 / Algorithm:
 *   1. 根据像素命中的三角形索引获取三个顶点
 *      Get three vertices from triangle index hit by pixel
 *   2. 计算梯度：grad_color = grad_render * probWeight * barycentricWeight
 *      Compute gradient: grad_color = grad_render * probWeight * barycentricWeight
 *   3. 使用 atomicAdd 将梯度累加到对应顶点
 *      Use atomicAdd to accumulate gradients to corresponding vertices
 *
 * 融合优化 / Fusion Optimization:
 *   直接在 kernel 内完成梯度乘法，避免中间张量分配
 *   Performs gradient multiplication directly within kernel, avoiding intermediate tensor allocation
 */
__global__ void calGradColorPointSampleFusedKernel(
    const int *__restrict__ triPixelSample,
    const int *__restrict__ triangles,
    const float *__restrict__ grad_imgRender,
    const float *__restrict__ imgProbWeightSample,
    const float *__restrict__ imgWeightSample,
    const int batchSize, const int height, const int width,
    const int numSample, const int numPoints,
    float *__restrict__ grad_colorPointsSample)
{
    // --- 线程索引计算 / Thread Index Calculation ---
    int idxBatch = blockIdx.z;
    int idxSample = blockIdx.y;
    int idxPixel = threadIdx.x + blockIdx.x * blockDim.x;

    // --- 边界检查 / Boundary Check ---
    if (idxBatch >= batchSize || idxSample >= numSample || idxPixel >= (height * width))
        return;

    // --- 获取命中三角形索引 / Get Hit Triangle Index ---
    int idxTri = triPixelSample[idxBatch * height * width * numSample + idxPixel * numSample + idxSample];
    if (idxTri == -1) return;

    // --- 提取三角形顶点索引 / Extract Triangle Vertex Indices ---
    int idxTriBase = idxTri * 3;
    int idxPointA = triangles[idxTriBase + 0];
    int idxPointB = triangles[idxTriBase + 1];
    int idxPointC = triangles[idxTriBase + 2];

    // --- 提取权重数据 / Extract Weight Data ---
    float ipw = imgProbWeightSample[idxBatch * height * width * numSample + idxPixel * numSample + idxSample];
    float alpha = imgWeightSample[idxBatch * height * width * numSample * 3 + idxPixel * numSample * 3 + idxSample * 3 + 0];
    float beta  = imgWeightSample[idxBatch * height * width * numSample * 3 + idxPixel * numSample * 3 + idxSample * 3 + 1];
    float gamma = imgWeightSample[idxBatch * height * width * numSample * 3 + idxPixel * numSample * 3 + idxSample * 3 + 2];

    // --- 提取渲染梯度 / Extract Render Gradients ---
    float giR = grad_imgRender[idxBatch * height * width * 3 + idxPixel * 3 + 0];
    float giG = grad_imgRender[idxBatch * height * width * 3 + idxPixel * 3 + 1];
    float giB = grad_imgRender[idxBatch * height * width * 3 + idxPixel * 3 + 2];

    // --- 计算各顶点梯度 / Compute Per-Vertex Gradients ---
    // 梯度公式: grad_vertex = grad_render * probWeight * barycentricWeight
    float gradAR = giR * ipw * alpha;
    float gradAG = giG * ipw * alpha;
    float gradAB = giB * ipw * alpha;

    float gradBR = giR * ipw * beta;
    float gradBG = giG * ipw * beta;
    float gradBB = giB * ipw * beta;

    float gradCR = giR * ipw * gamma;
    float gradCG = giG * ipw * gamma;
    float gradCB = giB * ipw * gamma;

    // --- 使用 atomicAdd 累加梯度 / Accumulate Gradients via atomicAdd ---
    int gradBaseA = idxBatch * numPoints * numSample * 3 + idxPointA * numSample * 3 + idxSample * 3;
    int gradBaseB = idxBatch * numPoints * numSample * 3 + idxPointB * numSample * 3 + idxSample * 3;
    int gradBaseC = idxBatch * numPoints * numSample * 3 + idxPointC * numSample * 3 + idxSample * 3;

    if (idxPointA >= 0 && idxPointA < numPoints)
    {
        atomicAdd(&grad_colorPointsSample[gradBaseA + 0], gradAR);
        atomicAdd(&grad_colorPointsSample[gradBaseA + 1], gradAG);
        atomicAdd(&grad_colorPointsSample[gradBaseA + 2], gradAB);
    }
    if (idxPointB >= 0 && idxPointB < numPoints)
    {
        atomicAdd(&grad_colorPointsSample[gradBaseB + 0], gradBR);
        atomicAdd(&grad_colorPointsSample[gradBaseB + 1], gradBG);
        atomicAdd(&grad_colorPointsSample[gradBaseB + 2], gradBB);
    }
    if (idxPointC >= 0 && idxPointC < numPoints)
    {
        atomicAdd(&grad_colorPointsSample[gradBaseC + 0], gradCR);
        atomicAdd(&grad_colorPointsSample[gradBaseC + 1], gradCG);
        atomicAdd(&grad_colorPointsSample[gradBaseC + 2], gradCB);
    }
}

/**
 * @brief 概率权重梯度计算 Kernel
 *        Probabilistic Weight Gradient Computation Kernel
 *
 * 算法流程 / Algorithm:
 *   1. 获取像素的相关点列表
 *      Get relative point list for pixel
 *   2. 计算梯度：grad_pw = grad_img_pw * img_pw / pw_point
 *      Compute gradient: grad_pw = grad_img_pw * img_pw / pw_point
 *   3. 使用 atomicAdd 累加到对应点
 *      Use atomicAdd to accumulate to corresponding points
 *
 * 数学推导 / Mathematical Derivation:
 *   img_pw = ∏ pw_point_i
 *   d(img_pw)/d(pw_point_k) = img_pw / pw_point_k
 *   grad_pw_point_k = grad_img_pw * img_pw / pw_point_k
 */
__global__ void calGradProbWeightDirectKernel(
    const float *__restrict__ grad_imgProbWeightSample,
    const int *__restrict__ imgRelative,
    const int *__restrict__ imgRelativeBE,
    const float *__restrict__ probWeightPointsSample,
    const float *__restrict__ imgProbWeightSample,
    const int batchSize, const int height, const int width,
    const int numSample, const int numRelativeMax, const int numPoints,
    float *__restrict__ grad_probWeightPointsSample)
{
    // --- 线程索引计算 / Thread Index Calculation ---
    int idxBatch = blockIdx.z;
    int idxSample = blockIdx.y;
    int idxPixel = threadIdx.x + blockIdx.x * blockDim.x;

    // --- 边界检查 / Boundary Check ---
    if (idxBatch >= batchSize || idxSample >= numSample || idxPixel >= (height * width))
        return;

    // --- 获取相关点范围 / Get Relative Point Range ---
    int idxRelativeBegin = imgRelativeBE[idxBatch * height * width * 2 + idxPixel * 2 + 0];
    int idxRelativeEnd = imgRelativeBE[idxBatch * height * width * 2 + idxPixel * 2 + 1];
    int numRelativeInPixel = idxRelativeEnd - idxRelativeBegin;

    // --- 无相关点则跳过 / Skip if No Relative Points ---
    if (numRelativeInPixel == 0) return;

    // --- 提取梯度数据 / Extract Gradient Data ---
    float giw = grad_imgProbWeightSample[idxBatch * height * width * numSample + idxPixel * numSample + idxSample];
    float imgw = imgProbWeightSample[idxBatch * height * width * numSample + idxPixel * numSample + idxSample];
    float grad = giw * imgw;

    // --- 遍历相关点，累加梯度 / Iterate Relative Points, Accumulate Gradients ---
    for (int i = idxRelativeBegin; i < idxRelativeEnd; i++)
    {
        int idxPoint = imgRelative[idxBatch * numRelativeMax + i];

        if (idxPoint >= 0 && idxPoint < numPoints)
        {
            float pw = probWeightPointsSample[idxBatch * numPoints * numSample + idxPoint * numSample + idxSample];

            // --- 防止除零 / Prevent Division by Zero ---
            if (pw > PROB_WEIGHT_EPS)
            {
                atomicAdd(&grad_probWeightPointsSample[idxBatch * numPoints * numSample + idxPoint * numSample + idxSample],
                          grad / pw);
            }
        }
    }
}


// ============================================================
// 误差计算 Kernel / Loss Computation Kernels
// ============================================================

/**
 * @brief 三角面像素索引范围获取 Kernel
 *        Triangle Pixel Index Range Retrieval Kernel
 *
 * 算法流程 / Algorithm:
 *   1. 遍历排序后的像素-三角形索引数组
 *      Iterate through sorted pixel-triangle index array
 *   2. 检测三角形索引变化，记录每个三角形的起止位置
 *      Detect triangle index changes, record start/end positions for each triangle
 *
 * 用途 / Purpose:
 *   为三角面误差计算提供像素范围，避免重复扫描
 *   Provides pixel ranges for triangle loss computation, avoiding redundant scanning
 */
__global__ void getTriPixelSampleLineRangeKernel(
    const int *__restrict__ triPixelSampleSorted,
    const int batchSize,
    const int numSample,
    const int numTriangles,
    const int width,
    const int height,
    int *__restrict__ triPixelSampleSortedRange)
{
    // --- 线程索引计算 / Thread Index Calculation ---
    int idxBatch = blockIdx.z;
    int idxSample = blockIdx.y;
    int idxPixel = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.y * blockDim.x +
                   blockIdx.x * (blockDim.x * blockDim.y * blockDim.z);

    // --- 边界检查 / Boundary Check ---
    if (idxPixel >= width * height || idxBatch >= batchSize || idxSample >= numSample)
        return;

    // --- 获取当前像素的三角形索引 / Get Triangle Index for Current Pixel ---
    int idxTri = triPixelSampleSorted[idxBatch * width * height * numSample + idxPixel * numSample + idxSample];
    if (idxTri == -1)
        return;

    int rangeBase = idxBatch * numTriangles * numSample * 2 + idxTri * numSample * 2 + idxSample * 2;

    if (idxPixel == 0)
    {
        // 第一个像素：设置三角形起点
        // First pixel: set triangle start
        triPixelSampleSortedRange[rangeBase + 0] = idxPixel;
    }
    else
    {
        // 与前一个像素比较
        // Compare with previous pixel
        int idxTriPre = triPixelSampleSorted[idxBatch * width * height * numSample + (idxPixel - 1) * numSample + idxSample];

        if (idxTriPre != idxTri)
        {
            // 三角形切换：设置当前三角形起点和前一个三角形终点
            // Triangle transition: set current triangle start and previous triangle end
            triPixelSampleSortedRange[rangeBase + 0] = idxPixel;
            if (idxTriPre != -1)
            {
                int rangeBasePre = idxBatch * numTriangles * numSample * 2 + idxTriPre * numSample * 2 + idxSample * 2;
                triPixelSampleSortedRange[rangeBasePre + 1] = idxPixel;
            }
        }
    }

    // --- 处理最后一个像素 / Handle Last Pixel ---
    if (idxPixel == width * height - 1)
    {
        if (idxTri != -1)
        {
            triPixelSampleSortedRange[rangeBase + 1] = idxPixel + 1;
        }
    }
}

/**
 * @brief 三角面误差计算 Kernel
 *        Triangle Loss Computation Kernel
 *
 * 算法流程 / Algorithm:
 *   1. 获取三角形的像素索引范围
 *      Get pixel index range for triangle
 *   2. 遍历范围内的像素误差，计算平均值、最大值、最小值
 *      Iterate through pixel losses in range, compute average, max, min
 *
 * 用途 / Purpose:
 *   用于三角面质量评估，指导自适应细分和删除策略
 *   Used for triangle quality evaluation, guiding adaptive subdivision and removal strategies
 */
__global__ void calTriLossKernel(
    const float *__restrict__ lossImgSorted,
    const int *__restrict__ triPixelSampleSortedRange,
    const int batchSize,
    const int numTriangles,
    const int numSample,
    const int width,
    const int height,
    float* __restrict__ triLoss,
    float* __restrict__ triLossMax,
    float* __restrict__ triLossMin)
{
    // --- 线程索引计算 / Thread Index Calculation ---
    int idxBatch = blockIdx.z;
    int idxSample = blockIdx.y;
    int idxTriangular = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.y * blockDim.x +
                        blockIdx.x * (blockDim.x * blockDim.y * blockDim.z);

    // --- 边界检查 / Boundary Check ---
    if (idxSample >= numSample || idxTriangular >= numTriangles || idxBatch >= batchSize)
        return;

    // --- 获取像素范围 / Get Pixel Range ---
    int rangeBase = idxBatch * numTriangles * numSample * 2 + idxTriangular * numSample * 2 + idxSample * 2;
    int idxTriLineBegin = triPixelSampleSortedRange[rangeBase + 0];
    int idxTriLineEnd = triPixelSampleSortedRange[rangeBase + 1];

    // --- 无效范围检查 / Invalid Range Check ---
    if (idxTriLineBegin == -1 || idxTriLineEnd == -1)
        return;

    // --- 遍历像素误差，统计最值 / Iterate Pixel Losses, Compute Statistics ---
    float triLossOneMax = 0.0f;
    float triLossOneMin = INF_DEPTH;
    float triLossSum = 0.0f;

    for (int i = idxTriLineBegin; i < idxTriLineEnd; i++)
    {
        float lossVal = lossImgSorted[idxBatch * width * height * numSample + i * numSample + idxSample];

        if (lossVal > triLossOneMax)
            triLossOneMax = lossVal;
        if (lossVal < triLossOneMin)
            triLossOneMin = lossVal;

        triLossSum += lossVal;
    }

    // --- 写入结果 / Write Results ---
    int outBase = idxBatch * numTriangles * numSample + idxTriangular * numSample + idxSample;
    triLossMax[outBase] = triLossOneMax;
    triLossMin[outBase] = triLossOneMin;
    triLoss[outBase] = triLossSum / (idxTriLineEnd - idxTriLineBegin);
}