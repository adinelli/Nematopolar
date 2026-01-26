# Import relevant packages
using CairoMakie
using JLD
using Printf
using Statistics
using LaTeXStrings
using CSV
using DataFrames
using FileIO
using Colors
using Images
using ImageComponentAnalysis
using ImageDraw
using ImageMorphology
using ImageSegmentation
using EulerCharacteristic
using UnionFind
using Tables

include("./DefectAnalysis-Utilities.jl")
include("./Measure_Properties_Along_String.jl")

CairoMakie.activate!(type = "png")
eps = 1e-6

# IMPORTANT: Set directories for data and figures
dir_df  = "./Example_Data/"
dir_fig = "./Example_Output/"
isdir(dir_fig) || mkpath(dir_fig)  # Create output directory if it does not exist

# Read data frame in csv. The data frame is structured as follows:
# simul_idx | param1 | param2 | ...
df = CSV.read(dir_df*"DF.csv", DataFrame)
N_sim = nrow(df) # Number of simulations


# ------------------------------------------------------------------------------------------------------- #
# --------------------------------------- OPTIONS FOR ANALYSIS ------------------------------------------ #
# ------------------------------------------------------------------------------------------------------- #
# Parameters and flags
stepp = 10                    # Skips grid points when plotting nematic/polar fields
overwrite_flag      = true    # If true ⟶ Overwrite pre-existing data.
draw_mask_flag      = true    # If true ⟶ Draw the masked data.
exclude_patchy_flag = false   # If true ⟶ Exclude patchy regions (with holes) from the analysis.
nematic_flag        = true    # If true ⟶ Compute statistics for nematic defects.
polar_flag          = true    # If true ⟶ Compute statistics for polar defects.
plot_scale          = 1.0

options = Dict(
    "overwrite_flag"      => overwrite_flag,
    "draw_mask_flag"      => draw_mask_flag,
    "exclude_patchy_flag" => exclude_patchy_flag,
    "nematic_flag"        => nematic_flag,
    "polar_flag"          => polar_flag,
    "plot_scale"          => plot_scale
)

# Check that at least nematic_flag or polar_flag is true, otherwise exit.
if nematic_flag == false && polar_flag == false
    println("Error: At least one of the flags 'nematic_flag' or 'polar_flag' must be true.")
    exit(1)
end


# ------------------------------------------------------------------------------------------------------- #
function defect_analysis(idx, options)
    # Simulation index
    path = @sprintf("%d", idx)
    # Data folder
    dird  = dir_df*path*"/"
    println("Data in: $dird")

    # Import options
    overwrite_flag      = options["overwrite_flag"]
    draw_mask_flag      = options["draw_mask_flag"]
    exclude_patchy_flag = options["exclude_patchy_flag"]
    nematic_flag        = options["nematic_flag"]
    polar_flag          = options["polar_flag"]
    sc                  = options["plot_scale"]
    
    # Provide a list of file names corresponding to the content of dird, if dird exists.
    files_names = isdir(dird) ? readdir(dird) : []
    # Check if polar field and nematic field have been stored
    hasP = haskey(load(string(dird,files_names[1])), "P")
    hasQ = haskey(load(string(dird,files_names[1])), "Q")
    # Adapt flags for polar and nematic fields according to hasP and hasQ
    polar_flag   *= hasP
    nematic_flag *= hasQ

    # -------------------------- INITIALIZE OUTPUTS ----------------------- #
    # Create specific paths for outputs
    isdir(dir_fig*path) || mkpath(dir_fig*path)
    # Figure output directories and output file names
    csv_path = dir_fig*path*"/Defect_properties.csv"
    # Remove file if it exists and overwrite it
    isfile(csv_path) && rm(csv_path)

    # Build column names
    header = [:t]
    if polar_flag
        append!(header, [:NdefectP, :NdefectPlusP, :NdefectMinP, :Ndefect0P, :Lmean, :Lplus, :Lmin, :L0])
    end
    if nematic_flag
        append!(header, [:NdefectQ, :NdefectPlusQ, :NdefectMinQ, :Amean, :Aplus, :Amin])
    end
    # Create empty DataFrame with those headers
    header_line = DataFrame([Vector{Any}() for _ in header], header)
    # Write the header
    CSV.write(csv_path, header_line)
    
    # Specific folder for skeletons
    if draw_mask_flag
        dirf  = dir_fig*path*"/Skeleton-Masks/"
        isdir(dirf) || mkpath(dirf)
    end

    # Numbers of files to process
    num_files = length(files_names) 
    
    # Set parameters
    dt = df[idx, :StoreInter]
    L  = df[idx, :L]
    N  = df[idx, :N]
    Δx = L/N

    # Perform the analysis only if there are new files to process.
    if num_files > 0
        # Extract the size of the spatial grid.
        Nx, Ny = size(load(string(dird,files_names[1]), "C"))  # Extract grid size from concentration field
        # Build the grid
        x = 1:stepp:Nx
        y = 1:stepp:Ny
        Δx    = L/N
        Δy    = L/N

        # Import relevant parameters 
        a   = Float64(df[idx, :a])
        αp  = Float64(df[idx, :alphaP])
        βp  = Float64(df[idx, :betaP])
        kp  = Float64(df[idx, :kP])
        αQ  = Float64(df[idx, :alphaQ])
        βQ  = Float64(df[idx, :betaQ])
        kQ  = Float64(df[idx, :kQ])
        χ   = Float64(df[idx, :chi])
        ρ0  = Float64(df[idx, :rho0])        

        # Define all relevant fields (gradients)
        ∇ρ = zeros(Float64,N,N,2) # Gradients of density field
        ∇P = zeros(Float64,N,N,4) # Gradients of polar field
        ∇Q = zeros(Float64,N,N,4) # Gradients of nematic field
        ΔP = zeros(Float64,N,N,2) # Laplacians of polar field
        ΔQ = zeros(Float64,N,N,2) # Laplacians of nematic field
        
        # Define Ericksen stress field and molecular fields
        H  = zeros(Float64,N,N,2)   # Molecular field for nematic field
        σs = zeros(Float64,N,N,4)   # Stress tensor
        σa = zeros(Float64,N,N)     # Antisymmetric Ericksen stress

        # Lengthscale for arrows
        ls = 5
        # Arrow width for arrows
        aw = 7

        # Define arrays for periodic wrapping. Necessary to avoid
        # multiple allocations within functions.
        mask_full_PBC      = zeros(3*N, 3*N); 
        theta_top_left_PBC = zeros(2*N, 2*N); 
        M_top_left_PBC     = zeros(2*N, 2*N); 
        S_top_left_PBC     = zeros(2*N, 2*N); 
        Π_top_left_PBC     = zeros(2*N, 2*N); 
        ρ_top_left_PBC     = zeros(2*N, 2*N); 
        σa_top_left_PBC    = zeros(2*N, 2*N); 
        V_top_left_vector_field_PBC = zeros(2*N, 2*N, 2);

        # Data analysis for each snapshot
        for i=1:num_files
            t  = floor(Int,parse(Int, files_names[i][6:end-4])*dt)
            ρ  = load(string(dird,files_names[i]), "C")
            V  = load(string(dird,files_names[i]), "V")
            # Rescale speed by its maximal value
            max_V = sqrt(maximum(V[:,:,1].^2 .+ V[:,:,2].^2))
            V   ./= max_V
            Vx    = V[1:stepp:end,1:stepp:end,1]
            Vz    = V[1:stepp:end,1:stepp:end,2]
            
            # Store polar field
            P  = hasP ? load(string(dird,files_names[i]), "P") : nothing
            Px = hasP ? P[:,:,1] : nothing
            Pz = hasP ? P[:,:,2] : nothing
            thetaP = hasP ? atan.(Pz.+1e-6, Px) : nothing
            M_     = hasP ? sqrt.(Px.^2 .+ Pz.^2) : nothing

            # Store nematic field and order parameter
            Q  = hasQ ? load(string(dird,files_names[i]), "Q") : nothing
            Q1 = hasQ ? Q[:,:,1] : nothing
            Q2 = hasQ ? Q[:,:,2] : nothing
            thetaQ = hasQ ?  0.5*atan.(Q2.+1e-6, Q1) : nothing
            S_  = hasQ ? 2*sqrt.(Q1.^2 .+ Q2.^2) : nothing

            # ------------------------------------------------------------------------------------------------------- #
            # --------------------------------------- ANALYSIS OF POLAR FIELD --------------------------------------- #
            # ------------------------------------------------------------------------------------------------------- #
            if polar_flag == true
                # Individuate topological defects and apply a mask
                P_mask   = (M_/maximum(M_) .< 0.5)
                
                # Extend by periodic wrapping Q_arrows and mask
                mask  = periodic_wrapping_matrix(P_mask, mask_full_PBC)
                theta = top_left_periodic_wrapping_matrix(thetaP,theta_top_left_PBC)
                # Extend by periodic wrapping the order parameters (for energy computation)
                M     = top_left_periodic_wrapping_matrix(M_,M_top_left_PBC);
                S     = top_left_periodic_wrapping_matrix(S_,S_top_left_PBC);
                
                # Determine number of connected components. Distinguish between simply-connected
                # regions and regions with holes. Return a matrix simple_labels, defined on
                # the extended space [0,2w]x[h,3h], equal to 0 on the background regions and equal to n in regions
		        # occupied by string n.
                labels   = Segment_Central_Region(mask);
                if exclude_patchy_flag
                    simple_labels, patchy_labels = DetermineComponents_WithHoles(labels);
                    Nsimple_strings = maximum(simple_labels);
                    Npatchy_strings = maximum(patchy_labels);
                    Nstrings        = Nsimple_strings + Npatchy_strings;
                else
                    simple_labels = SortLabels_ConnectedComponents(labels,1);
                    Nsimple_strings = maximum(simple_labels);
                    Nstrings = Nsimple_strings
                end

                # Consider only simple regions for the analysis
                contoursP,contour_paths = ExtractContour(simple_labels);
                perimeters, pcharges    = Defect_Perimeter_and_Charge(contour_paths,theta,"Polar");
                areas                   = Defect_Area(simple_labels, Nstrings);
                order_parameters        = Value_Order_Parameters(simple_labels, M, S, Nstrings);
                # Compute string lengths from skeletonization:
                skeletons         = Skeletonize_Strings(simple_labels);
                skeleton_paths, orientation  = ExtractSkeletonPaths(skeletons,0);
                profiles, string_lengths, string_widths = String_Profiles_From_Skeletonization(skeleton_paths, simple_labels);
                string_lengths  .*= Δx   # Convert to physical units
                string_widths   .*= Δx

                # Compute number of strings with +1, -1 and 0 charges
                ρP_     = Nstrings;
                ρP_plus = sum(pcharges .== 1);
                ρP_min  = sum(pcharges .== -1);
                ρP_0    = sum(pcharges .== 0);
                # Average length of plus, min, and zero charge strings
                Lmean = length(string_lengths)>0 ? mean(string_lengths) : 0;
                Lplus = length(string_lengths[pcharges .==-1])>0 ? mean(string_lengths[pcharges .== 1]) : 0;
                Lmin  = length(string_lengths[pcharges .== 1])>0 ? mean(string_lengths[pcharges .== -1]) : 0;
                L0    = length(string_lengths[pcharges .== 0])>0 ? mean(string_lengths[pcharges .== 0])  : 0;
                # Average width of plus, min, and zero charge strings
                wmean = length(string_widths)>0  ? mean(string_widths) : 0;
                wplus = length(string_widths[pcharges .==-1])>0 ? mean(string_widths[pcharges .== 1]) : 0;
                wmin  = length(string_widths[pcharges .== 1])>0 ? mean(string_widths[pcharges .== -1]) : 0;
                w0    = length(string_widths[pcharges .== 0])>0 ? mean(string_widths[pcharges .== 0])  : 0;
                # Average order parameters:
                # Background order parameters
                P0     = mean(order_parameters[1,1]);
                S0     = mean(order_parameters[1,2]);
                # Order parameters inside strings (polar and nematic)
                P_mean = length(order_parameters[2:end,1])>0 ? mean(order_parameters[2:end,1]) : 0;
                S_mean = length(order_parameters[2:end,2])>0 ? mean(order_parameters[2:end,2]) : 0;
                P_plus = length(order_parameters[2:end,1][pcharges .==  1])>0 ? mean(order_parameters[2:end,1][pcharges .==  1]) : 0;
                S_plus = length(order_parameters[2:end,2][pcharges .==  1])>0 ? mean(order_parameters[2:end,2][pcharges .==  1]) : 0;
                P_min  = length(order_parameters[2:end,1][pcharges .== -1])>0 ? mean(order_parameters[2:end,1][pcharges .== -1]) : 0;
                S_min  = length(order_parameters[2:end,2][pcharges .== -1])>0 ? mean(order_parameters[2:end,2][pcharges .== -1]) : 0;
            end

            # ------------------------------------------------------------------------------------------------------- #
            # --------------------------------------- ANALYSIS OF NEMATIC FIELD ------------------------------------- #
            # ------------------------------------------------------------------------------------------------------- #
            if nematic_flag==true
                # Individuate topological defects and apply a mask
                Q_mask = (S_/maximum(S_) .< 0.5)

                # Extend by periodic wrapping Q_arrows and mask
                mask  = periodic_wrapping_matrix(Q_mask,mask_full_PBC)
                theta = top_left_periodic_wrapping_matrix(thetaQ,theta_top_left_PBC)
                
                # Determine number of connected components. This implements PBC 
                # and returns a matrix defined only on the top left quadrants of the grid.
                labels = Segment_Central_Region(mask);
                simple_labels = SortLabels_ConnectedComponents(labels,1);
                Ndefects = maximum(simple_labels);

                # Consider only simple regions for the analysis
                contoursQ, contour_paths = ExtractContour(simple_labels);
                perimeters, charges      = Defect_Perimeter_and_Charge(contour_paths,theta,"Nematic");
                defect_areas = perimeters.^(2) /(4*π);

                # Compute number of strings with +1, -1 and 0 charges
                ρQ_plus = sum(charges .== 0.5);
                ρQ_min  = sum(charges .== -0.5);
                ρQ_     = ρQ_plus+ρQ_min;
                # Average length of plus, min, and zero charge strings
                Aplus = length(defect_areas[charges .==  0.5])>0 ? mean(defect_areas[charges .== 0.5])*(Δx^2)  : 0;
                Amin  = length(defect_areas[charges .== -0.5])>0 ? mean(defect_areas[charges .== -0.5])*(Δx^2) : 0;
                Amean = (ρQ_plus * Aplus + ρQ_min * Amin)/(ρQ_+1.e-6);
            end

            # ------------------------------------------------------------------------------------------------------- #
            # --------------------------------------------- DATA STORAGE -------------------------------------------- #
            # ------------------------------------------------------------------------------------------------------- #
            row = (; t = [t] )
            if polar_flag
                row = merge(row, (; NdefectP = [ρP_], NdefectPlusP = [ρP_plus], NdefectMinP = [ρP_min], Ndefect0P = [ρP_0], 
                                    Lmean = [Lmean], Lplus = [Lplus], Lmin = [Lmin], L0 = [L0],
                                    wmean = [wmean], wplus = [wplus], wmin = [wmin], w0 = [w0],
                                    P0 = [P0], S0 = [S0],
                                    Pmean = [P_mean], Smean = [S_mean], Pplus = [P_plus], Splus = [S_plus],
                                    Pmin = [P_min], Smin = [S_min] ))
            end

            if nematic_flag
                row = merge(row, (; NdefectQ = [ρQ_], NdefectPlusQ = [ρQ_plus], NdefectMinQ = [ρQ_min],
                                    Amean = [Amean], Aplus = [Aplus], Amin = [Amin] ))
            end

            # Append to an existing CSV file
            CSV.write(csv_path, row, append=true)

            # ------------------------------------------------------------------------------------------------------- #
            # ----------------------------------------- PLOT ISOLATED DEFECTS --------------------------------------- #
            # ------------------------------------------------------------------------------------------------------- #
            if draw_mask_flag
                # Draw figure corresponding to the mask
                fig       = Figure(size = (1000*sc, 1000*sc))
                ax        = Makie.Axis(fig[1,1], xlabel = "x", ylabel = "y", aspect = DataAspect())
                # Plot masks 
                h         = heatmap!(ax, M[Nx:2*Nx,1:Ny]+(skeletons[Nx:2*Nx,1:Ny].>0)+(contoursP[Nx:2*Nx,1:Ny].>0), colormap=:YlOrRd_9, colorrange = (0,1))
                # Add nematic field
                Colorbar(fig[1, 2], h, colorrange=(0,1))
                # Axis layout
                tightlimits!(ax)
                hideydecorations!(ax)
                hidexdecorations!(ax)
                # Save fig* in dirf* with corresponding time.
                save(string(dirf,@sprintf("%04i",i),".png"), fig)
            end
        end
    end
end


# ------------------------------------------------------------------------------------------------------- #
# -------------------------------------- MAIN FUNCTION FOR ANALYSIS ------------------------------------- #
# ------------------------------------------------------------------------------------------------------- #
curr_dir = string(@__DIR__)

# Loop over all simulations and perform defect analysis

for i in 1:N_sim
    dir_data = dir_df*string(i)
    if isdir(dir_data)
        try
            defect_analysis(i, options)
        catch
            println("Error in defect_analysis for simulation index: ", i)
           continue
        end
    end
end