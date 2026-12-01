/**
 * @file ext.cpp
 * @brief PyTorch C++ Extension 绑定 / PyTorch C++ Extension Bindings
 *
 * 功能概述 / Overview:
 *   使用 PYBIND11_MODULE 将 CUDA 操作函数暴露给 Python 端，
 *   使 Python 代码可以通过 _C 模块直接调用 CUDA kernel。
 *   Exposes CUDA operation functions to Python via PYBIND11_MODULE,
 *   enabling Python code to call CUDA kernels directly through the _C module.
 *
 * 调用关系 / Call Chain:
 *   Python: _C.probabilistic_rasterize_cuda()
 *     -> ext.cpp: probabilistic_rasterize_cuda
 *       -> ProbabilisticRasterizeOps.cu: probabilisticRasterizeCuda()
 *         -> RasterizeKernels.cu: 各个 CUDA kernel
 *
 * 编译方式 / Build Method:
 *   通过 setup.py 中的 CUDAExtension 自动编译，生成 diff_prob_rasterize._C 模块。
 *   Automatically compiled via CUDAExtension in setup.py, producing diff_prob_rasterize._C module.
 */

#include "ProbabilisticRasterizeOps.h"

/**
 * @brief PyTorch C++ Extension 模块定义 / PyTorch C++ Extension Module Definition
 *
 * TORCH_EXTENSION_NAME 由 setup.py 中的 name 参数自动设置为 "diff_prob_rasterize._C"。
 * TORCH_EXTENSION_NAME is automatically set to "diff_prob_rasterize._C" by the name parameter in setup.py.
 */
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // --- 前向传播 / Forward Pass ---
    m.def("probabilistic_rasterize_cuda", &probabilisticRasterizeCuda,
          "Probabilistic rasterization forward pass");

    // --- 反向传播 / Backward Pass ---
    m.def("probabilistic_rasterize_backward_cuda", &probabilisticRasterizeBackwardCuda,
          "Probabilistic rasterization backward pass");

    // --- 误差计算 / Loss Computation ---
    m.def("cal_tri_loss_cuda", &calTriLossCuda,
          "Calculate per-triangle loss statistics");
}