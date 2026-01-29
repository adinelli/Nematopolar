# Active topological strings in renewing nematopolar fluids
This repository contains the code used for $2d$ hydrodynamics simulations and data analysis of nematopolar fluids, 
as used in the article [Active topological strings in renewing nematopolar fluids](https://arxiv.org/abs/2601.18307),
Dinelli, Dumoulin, Kruse (2026).

```julia
(@v1.10) pkg>  status
Status `~/.julia/environments/v1.10/Project.toml`
  [336ed68f] CSV v0.10.15
⌃ [052768ef] CUDA v5.8.3
⌃ [a93c6f00] DataFrames v1.8.0
  [8bb1440f] DelimitedFiles v1.9.1
⌃ [31c24e10] Distributions v0.25.120
⌃ [7a1cc6ca] FFTW v1.9.0
  [4138dd39] JLD v0.13.5
⌃ [682c06a0] JSON v0.21.4
  [ade2ca70] Dates
  [d6f4376e] Markdown
  [de0858da] Printf
  [9a3f8284] Random
```
```julia
using CUDA
CUDA.versioninfo()

CUDA toolchain: 
- runtime 13.0, artifact installation
- driver 580.105.8 for 13.0
- compiler 13.0

CUDA libraries: 
- CUBLAS: 13.0.2
- CURAND: 10.4.0
- CUFFT: 12.0.0
- CUSOLVER: 12.0.4
- CUSPARSE: 12.6.3
- CUPTI: 2025.3.1 (API 130001.0.0)
- NVML: 13.0.0+580.105.8

Julia packages: 
- CUDA: 5.8.3
- CUDA_Driver_jll: 13.0.1+0
- CUDA_Compiler_jll: 0.2.1+0
- CUDA_Runtime_jll: 0.19.1+0

Toolchain:
- Julia: 1.10.0
- LLVM: 15.0.7
```


```julia
(@v1.12) pkg> status
Status `~/.julia/environments/v1.12/Project.toml`
  [336ed68f] CSV v0.10.15
  [052768ef] CUDA v5.9.6
  [a93c6f00] DataFrames v1.8.1
  [31c24e10] Distributions v0.25.123
  [7a1cc6ca] FFTW v1.10.0
  [4138dd39] JLD v0.13.5
```
```julia
using CUDA
CUDA.versioninfo()

CUDA toolchain: 
- runtime 13.0, artifact installation
- driver 580.105.8 for 13.1
- compiler 13.1

CUDA libraries: 
- CUBLAS: 13.1.0
- CURAND: 10.4.0
- CUFFT: 12.0.0
- CUSOLVER: 12.0.4
- CUSPARSE: 12.6.3
- CUPTI: 2025.3.1 (API 13.0.1)
- NVML: 13.0.0+580.105.8

Julia packages: 
- CUDA: 5.9.6
- GPUArrays: 11.3.4
- GPUCompiler: 1.7.5
- KernelAbstractions: 0.9.39
- CUDA_Driver_jll: 13.1.0+2
- CUDA_Compiler_jll: 0.4.1+1
- CUDA_Runtime_jll: 0.19.2+0

Toolchain:
- Julia: 1.12.4
- LLVM: 18.1.7
```
