"""
@file setup.py
@brief 概率光栅化 CUDA Extension 构建配置 / Probabilistic Rasterization CUDA Extension Build Configuration

功能概述 / Overview:
  配置 PyTorch C++ Extension 的编译参数，将 CUDA 源码编译为 Python 可调用的模块。
  Configures PyTorch C++ Extension build parameters, compiling CUDA source code into
  a Python-callable module.

编译产物 / Build Output:
  - 模块名: diff_prob_rasterize._C
  - 源文件: ProbabilisticRasterizeOps.cu, RasterizeKernels.cu, ext.cpp
  - 编译器: nvcc (CUDA) + g++ (C++)

编译参数 / Build Arguments:
  - -O3: 最高级别优化 / Maximum optimization level
  - -std=c++17: 使用 C++17 标准 / Use C++17 standard
  - --expt-extended-lambda: 启用扩展 lambda 表达式 / Enable extended lambda expressions
  - --use_fast_math: 启用快速数学运算（牺牲精度换性能）/ Enable fast math (trade precision for performance)
  - -lineinfo: 保留行号信息（用于调试）/ Preserve line info (for debugging)

安装方式 / Installation:
  pip install .
  或 / or
  python setup.py develop
"""

from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension
import os

# 获取当前脚本所在目录的绝对路径 / Get absolute path of current script directory
os.path.dirname(os.path.abspath(__file__))

setup(
    name="diff_prob_rasterize",           # 包名 / Package name
    packages=['diff_prob_rasterize'],     # 包含的 Python 包 / Included Python packages
    version='1.3.2',                      # 版本号 / Version number
    ext_modules=[
        CUDAExtension(
            name="diff_prob_rasterize._C",  # C++ Extension 模块名 / C++ Extension module name
            sources=[
                "ProbabilisticRasterizeOps.cu",  # CUDA 操作实现 / CUDA operation implementations
                "RasterizeKernels.cu",           # CUDA kernel 实现 / CUDA kernel implementations
                "ext.cpp"                        # Pybind11 绑定 / Pybind11 bindings
            ],
            extra_compile_args={
                "nvcc": [
                    "-O3",                      # 最高级别优化 / Maximum optimization
                    "-std=c++17",               # C++17 标准 / C++17 standard
                    "--expt-extended-lambda",   # 扩展 lambda 支持 / Extended lambda support
                    "--use_fast_math",           # 快速数学运算 / Fast math operations
                    "-lineinfo"                 # 调试行号信息 / Debug line info
                ]
            }
        )
    ],
    cmdclass={
        'build_ext': BuildExtension  # 使用 PyTorch 自定义构建命令 / Use PyTorch custom build command
    }
)