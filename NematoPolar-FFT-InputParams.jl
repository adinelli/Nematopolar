dir = "/srv/beegfs/scratch/users/d/dinelli/Wiggling-Extended/" 
localpath = "home/alberto/Documents/Lavoro/Preliminary_Data/" 
idx = Base.parse(Int, ENV["SLURM_ARRAY_TASK_ID"])
@show fn = "$idx/" 
file = joinpath(dir, fn) 
mkpath(file) 
println("path_c = ", dir)
println("path_l = ", localpath)
println(idx) 
# Code adapted from Ludovic Dumoulin's Utlities package: https://github.com/Lu-Dumoulin/Utilities
# This code loads imports the parameters from a data frame and starts the simulations.
using CUDA      # For GPU
using JLD       # For optimal data storage in Julia data format .jld.
using FFTW      # Library for Fast Fourier Transform.
using Printf    # Provides formatted output functions similar to the C library "printf".
using Roots     # Contains find_root() to find the roots of algebraic equations. 
using Random    # Random number generator.
using Printf
using Statistics
using FileIO
using CSV
using DataFrames
using DelimitedFiles
using Dates
using Glob

# Include Utilities
include("../Utilities/using.jl")

# Import data frame with input parameters
dir_df = @__DIR__
df = CSV.read(joinpath(dir_df,"DF.csv"), DataFrame)[idx,:]

# ------ Initialization of simulation grids ------- #
# System size (square)
const L  = Float64(df[:L])
const N  = Int(df[:N]);
const Δ  = L / N
const Δ2 = Δ^2
# Time step, final time, storage time interval.
global Δtmin = Float64(df[:dt_min])
const Tf = Int(df[:Tf]+1)
const Δt_Store = Float64(df[:StoreInter])
const Δt_check = 0.5;

@show Δ2/Δtmin*0.5

# Space grid [-L/2,L/2]x[-L/2,L/2]
x  = CuArray{Float64}([-L/2 + i*Δ for i = 0:N-1])
y  = CuArray{Float64}([-L/2 + i*Δ for i = 0:N-1])
# Reciprocal-space grid
kx  = CuArray{Float64}(2*pi*rfftfreq(N, 1/Δ)); # rfft() creates N/2+1 qx-values
ky  = CuArray{Float64}(2*pi*fftfreq(N, 1/Δ))   # fft() creates N qy-values
const Lkx::Int = length(kx);                   # N/2+1
# Squared reciprocal vectors
kx2 = kx.*kx
ky2 = ky.*ky
# FFT tools to calculate derivatives
W  = plan_rfft(CUDA.ones(Float64, N, N))    # Fourier-transform matrix operator
Wi = inv(W)                                   # Inverse-Fourier transform

# ------ GPU parameters ↔ Real space mapping ------- #
# We divide the (N, N) grid into Bx*By blocks, which are further divided into wraps.
# We assign a wrap to each point of the real space grid. 
WrapsT::Int = 16                            # N. of wraps per block
B::Int = ceil(Int, N/WrapsT)               # N. of blocks along x
# Each block has size (WrapsT * WrapsT). 
block_dim = (WrapsT, WrapsT)               # Dimension of each block
grid_dim = (B, B)                          # Dimension of grid

# ------ GPU parameter ↔ Reciprocal space mapping ------ #
# Note that we first do rfft along x, then fft along y, hence the asymmetric grid
# The +1 is for the k=0 mode.
gridFFT_dim = (div(B,2)+1, B)

# ------ System parameters ------ #
# Actin density parameters
@show const Rd  = Float64(df[:Rd])
@show const D0  = Float64(df[:D0])
# Free energy parameters
@show const ar  = Float64(df[:ar])
@show const ap  = Float64(df[:ap])
@show const bp  = Float64(df[:bp])
@show const kp  = Float64(df[:kp])
@show const aQ  = Float64(df[:aQ])
@show const bQ  = Float64(df[:bQ])
@show const kQ  = Float64(df[:kQ])
@show const χ   = Float64(df[:chi])
# Polar field
@show const ν1 = Float64(df[:nu1])      # Flow alignment
@show const ν2 = Float64(df[:nu2])      # Flow alignment
@show const λ  = Float64(df[:lambda])   # Flow alignment for Q
@show const Γ  = Float64(df[:Gamma])    # Relaxation time to the molecular field
@show const εP = Float64(df[:eps_P])    # Active extensile term
@show const εQ = Float64(df[:eps_Q])    # Active extensile term
# Active stress
@show const ζC  = Float64(df[:zetac]) 
@show const ζp  = Float64(df[:zetap])
@show const ζp2 = Float64(df[:zetap2]) 
@show const ζQ  = Float64(df[:zetaQ])
# Viscosity
@show const ξ   = 1.0
# Critical actin concentration for polarized state
@show const C0  = Float64(df[:C0])
# Initialization
@show const Initialization = String(df[:Initialization])
@show const seed = Int(df[:seed]) 
@show const η0   = Float64(df[:eta0])
@show const ηP   = Float64(df[:etaP])
@show const ηQ   = Float64(df[:etaQ])

println("Parameters have been initialized.")
