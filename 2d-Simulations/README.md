The Julia scripts in this folder are used to run GPU simulations of $2d$ nematopolar systems with periodic boundary conditions.

The folder contains:
- `NematoPolar-FFT-Main.jl` : main script for simulations.
- `NematoPolar-FFT-Kernels.jl`: contains the CPU functions for initialization and GPU Kernels.
- `NematoPolar-FFT-InputParams.jl`: specify the parameters of the simulation, together with the output data folder.
- `4Strings-InitialConditions/`: folder containing the two examples of initial conditions with 4 topological strings (2 positive, 2 negative) employed for the simulations reported in the main text.

## Data
Data are stored in .jld format. The stored fields are `[C,V,P,Q]`, respectively corresponding to 
the density field (scalar) and the velocity, polar and nematic fields (vectorial).

## How to run
- Edit `NematoPolar-FFT-InputParams.jl` to change the simulation parameters.
- Run `julia NematoPolar-FFT-Main.jl`.
