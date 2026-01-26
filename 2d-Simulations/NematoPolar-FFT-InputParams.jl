# This code loads the parameters of the simulation.
using CUDA             # For GPU
using JLD              # For data storage in Julia data format .jld.
using FFTW             # Library for Fast Fourier Transform.
using Printf           # Provides formatted output functions similar to the C library "printf".
using Roots            # Contains find_root() to find the roots of algebraic equations. 
using Random           # Random number generator.
using Printf
using Statistics
using FileIO
using CSV
using DataFrames
using DelimitedFiles
using Dates
using Glob

# Output file path 
file = "./Data/"
isdir(file) || mkpath(file)  # Create directory if it does not exist


# ------ Initialization of simulation grids ------- #
# System size (square)
const L  = 10;
const N  = 512;    # Must be a power of 2!
const Δ  = L / N
const Δ2 = Δ^2

# Time step, final time, storage time interval.
global Δtmin = 0.01;
const Tf = Int(5e3);
const Δt_Store = 1e2;
const Δt_check = 0.5;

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
@show const Rd  = Float64(5.0)         # Renewal rate ( τ^{-1} )
@show const D0  = Float64(1e-4)        # Diffusivity
# Free energy parameters
@show const a   = Float64(1.0)          # Steric coefficient
@show const αp  = Float64(0.0)          # Pre-factor of p^2 term
@show const βp  = Float64(0.1)          # Pre-factor of p^4 term
@show const kp  = Float64(0.0001)       # Elastic constant for p
@show const αQ  = Float64(0.1)          # Pre-factor of Q^2 term
@show const βQ  = Float64(0.1)          # Pre-factor of Q^4 term
@show const kQ  = Float64(0.0001)       # Elastic constant for Q
@show const χ   = Float64(0.1)          # Nematopolar coupling
# Polar/nematic field dynamics
@show const ν1 = Float64(0.0)           # Flow alignment for P
@show const ν2 = Float64(0.0)           #
@show const λ  = Float64(0.0)           # Flow alignment for Q
@show const Γ  = Float64(1.0)           # Rotational viscosity for P, Q
@show const εP = Float64(0.0)          # Active extensile term
@show const εQ = Float64(0.0)           # Active extensile term
# Active stress
@show const ζρ  = Float64(0.0)          # Isotropic contractility
@show const ζp  = Float64(0.0)          # Anisotropic stress coefficients (polar)
@show const ζp2 = Float64(0.0) 
@show const ζQ  = Float64(0.0)          # Anisotropic stress coefficient (nematic)
# Viscosity
@show const ξ   = Float64(1.0)
# Density
@show const ρ0  = Float64(0.6)          
# Initialization
@show const Initialization = "Homogeneous" # Choose between "Homogeneous", "Polarized","Loop"
@show const seed = Int(123)                # Seed for random number generator
@show const η0   = Float64(0.2)            # Noise amplitude for initial conditions on density
@show const ηP   = Float64(0.2)
@show const ηQ   = Float64(0.2)

println("Parameters have been initialized.")
