# Code adapted from Ludovic Dumoulin's Utlities package: https://github.com/Lu-Dumoulin/Utilities
# This code creates a data frame with the parameters used in simulations.

include("../../Utilities/using.jl")
using_pkg("DelimitedFiles, CSV, DataFrames, JLD, Random")
using_mod(".JulUtils")

dir = @__DIR__
 
# System size (square) with N×N nodes.
L0     = 10
N0     = 512
L_     = L0*[1]
N_     = N0*[1]    # Power of 2
Δtmin_ = [1e-2]    #, 5e-3, 2e-3, 1e-3, 5e-4, 2e-4, 1e-4]
Tf_    = [3e5]
Δt_Store_ = [1e3]

# Actin density parameters
Rd_  = [0,5]
D0_  = [1e-4] 

# Active stress
ζc_  = [0.]    # Active stress coefficient (for simplicity, set equal to ar)
ζp_  = [0] 
ζp2_ = [0]
ζQ_  = [0.]

# Free energy parameters
ar_  = [1.]   #ζc_
ap_  = [0]
bp_  = [0.1]
kp_  = [0.0001]
aQ_  = [0.1]
bQ_  = [0.1]
kQ_  = [0.0001]
χ_   = [0.1]

# Polar field
ν1_ = [0.]        # Flow alignment 1
ν2_ = [0.]        # Flow alignment 2
λ_  = [0.]        # Flow alignment for Q
Γ_  = [1.0]       # Relaxation rate of the molecular field
εP_ = [0.0]       # Active elongation (p)
εQ_ = [0.0]       # Active elongation (Q)

# Actin concentration
C0_ = [0.6]


# ------ INITIALIZATION SETTINGS ------ #
# List of possible initializations for the system
InitializationList = ["Homogeneous","Polarized","Loop"];
# Select initialization from the above list
Initialization_ = [InitializationList[2]]
# Add Gaussian white noise on top of initial conditions in real space. Noiseless case corresponds to ε=0.
seed_ = [1]      # Seed of random number generator
η0_   = [0.2]   # Noise amplitude for density fields.
ηP_   = [0.2]   # Noise amplitude for polar field.
ηQ_   = [0.2]   # Noise amplitude for polar field.

listname = ["L", "N", "C0", "Rd", "D0", "ar", "ap", "bp", "kp", "aQ", "bQ", "kQ", "chi", "nu1", "nu2", "lambda", "Gamma", "eps_P", "eps_Q", "zetac", "zetap", "zetap2", "zetaQ", "dt_min", "Tf", "StoreInter", "Initialization", "eta0", "etaP", "etaQ", "seed"]
listtab  = [L_,   N_,  C0_,  Rd_,  D0_,  ar_,  ap_,  bp_,  kp_,  aQ_,  bQ_,  kQ_,    χ_,   ν1_,   ν2_,       λ_,      Γ_,     εP_,     εQ_,     ζc_,     ζp_,     ζp2_,     ζQ_,   Δtmin_,  Tf_,    Δt_Store_,  Initialization_,    η0_,    ηP_,    ηQ_,  seed_]

# Generate a dataframe where the first column corresponds to the simulation number
df = generate_dataframe(listname, listtab; fn="NO");
for i=1:nrow(df)
    # Ensure that, in the presence of contractility, Rd>0
    zr = df[i, :zetac]
    Rd = df[i, :Rd]
    zr = (Rd>0) ? zr : 0
    df[i, :zetac] = zr
    # Adapt steric repulsion to zr
    df[i, :ar]    = (zr>0) ? zr : 1.0
    # Ensure that aQ = bQ to promote <Q>=1.
    aQ  = df[i, :aQ]
    df[i, :bQ] = aQ
    # Adapt flow-alignment parameters
    nu1 = df[i, :nu1]
    df[i, :nu2] = nu1
    Lx = df[i, :L]
    df[i, :N] = Lx/L0*N0
end
unique!(df)
insertcols!(df, 1, :fn => 1:nrow(df))
CSV.write(joinpath(dir,"DF.csv"), df)

println("Number of sims: ", nrow(df))