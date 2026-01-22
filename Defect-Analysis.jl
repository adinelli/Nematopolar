include("../../Utilities/using.jl")
using_pkg("CairoMakie, JLD, Printf, Statistics, LaTeXStrings, CSV, DataFrames, FileIO, Colors, Images, ImageComponentAnalysis, ImageDraw, ImageMorphology, ImageSegmentation, EulerCharacteristic, UnionFind, Tables")
using_mod(".PictUtils")
include("./DefectAnalysis-Utilities.jl")
include("./Measure_Properties_Along_String.jl")

CairoMakie.activate!(type = "png")

eps = 1e-6

# Choose directories for data and where to store figures
dir_df = "./"
dir_fig = "./Figures/"

# Read data frame in csv. The data frame is structured as follows:
# simul_idx | param1 | param2 | ...
df = CSV.read(dir_df*"DF.csv", DataFrame)
N_sim = nrow(df)    # Number of simulations


# ------------------------------------------------------------------------------------------------------- #
# --------------------------------------- OPTIONS FOR ANALYSIS ------------------------------------------ #
# ------------------------------------------------------------------------------------------------------- #
# Parameters and flags
stepp = 10                    # Skips grid points when plotting nematic/polar fields
overwrite_flag      = true    # If true ⟶ Overwrite pre-existing data.
draw_mask_flag      = false   # If true ⟶ Draw the masked data.
exclude_patchy_flag = false   # If true ⟶ Exclude patchy regions (with holes) from the analysis.
nematic_flag        = true    # If true ⟶ Compute statistics for nematic defects.
polar_flag          = true    # If true ⟶ Compute statistics for polar defects.
plot_scale          = 1.0
K                   = 1       # Number of snapshots over which to average the defect properties (starting from the end)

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
    dird  = dir_df*"Data/"*path*"/"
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
    # Figure output directories and output file names
    csv_path = dir_fig*path*"/Defect_properties.csv"
    # Remove file if it exists and overwrite it
    isfile(csv_path) && rm(csv_path)

    # Build column names
    header = [:t]
    if polar_flag
        append!(header, [:rhoP, :rhoplus, :rhomin, :rho0, :Lmean, :Lplus, :Lmin, :L0])
    end
    if nematic_flag
        append!(header, [:rhoQ, :rhoplusQ, :rhominQ, :Amean, :Aplus, :Amin])
    end
    # Create empty DataFrame with those headers
    header_line = DataFrame([Vector{Any}() for _ in header], header)
    # Write the header
    CSV.write(csv_path, header_line)
    
    # Create the paths for the images
    dirf  = dir_fig*path*"/Defect_Analysis/"
    mkpath(dirf)
    num_files = length(files_names)    # Number of files
    # If in the target folder there are already .png files stored, the total number of images to produce 
    # is equal to num_files minus the number of pictures in dirf.
    num_pict = length(filter!(endswith(".png"), readdir(dirf))); 

    # Create directories for profiles
    dirf_profiles    = ["/Profiles_Density/", "/Profiles_Pressure/", "/Profiles_AntiSymmetric_Stress/", "/Profiles_Velocity/", "/Profiles_Q/", "/Profiles_P/"]
    @. dirf_profiles = dir_fig*path*dirf_profiles
    for _dirf in dirf_profiles
        mkpath(_dirf)
    end
    
    if overwrite_flag
        # Set num_pict to 0 and overwrite pre-existing data
        num_pict=0
    end
    println(num_files-num_pict, " / ", num_files) 
    
    # Set parameters
    dt = df[idx, :StoreInter]
    L  = df[idx, :L]
    N  = df[idx, :N]
    Δx = L/N

    # Perform the analysis only if there are new files to process.
    if num_files > 0 && num_files > num_pict
        # Extract the size of the spatial grid.
        Nx, Ny = size(load(string(dird,files_names[1]), "C"))
        # Build the grid
        x = 1:stepp:Nx
        y = 1:stepp:Ny
        Δx    = L/N
        Δy    = L/N

        # Import relevant parameters 
        ar  = Float64(df[idx, :ar])
        ap  = Float64(df[idx, :ap])
        bp  = Float64(df[idx, :bp])
        kp  = Float64(df[idx, :kp])
        aQ  = Float64(df[idx, :aQ])
        bQ  = Float64(df[idx, :bQ])
        kQ  = Float64(df[idx, :kQ])
        χ   = Float64(df[idx, :chi])
        C0  = Float64(df[idx, :C0])        

        # Define all relevant fields (gradients)
        ∇C = zeros(Float64,N,N,2) # Gradients of density field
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
        C_top_left_PBC     = zeros(2*N, 2*N); 
        σa_top_left_PBC    = zeros(2*N, 2*N); 
        V_top_left_vector_field_PBC = zeros(2*N, 2*N, 2);

        # Data analysis for each snapshot (except t==0)
        for i=2:num_files
            t  = floor(Int,parse(Int, files_names[i][6:end-4])*dt)
            C  = load(string(dird,files_names[i]), "C")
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
                contours, contour_paths = ExtractContour(simple_labels);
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
                ρP_     = Nstrings #/ (L^2);
                ρP_plus = sum(pcharges .== 1)  #/ (L^2);
                ρP_min  = sum(pcharges .== -1) #/ (L^2);
                ρP_0    = sum(pcharges .== 0)  #/ (L^2);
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
                
                #=
                # Draw profiles inside each string. 
                # Compute all relevant quantities.# Compute gradients

                Compute_∇C!(C, ∇C, N, Δx)
                if hasP
                    Compute_∇P!(P, ∇P, ΔP, N, Δx)
                end
                if hasQ
                    Compute_∇Q!(Q, ∇Q, ΔQ, N, Δx)
                end

                # Compute Ericksen stress
                Compute_Ericksen_Stress!(σs, σa, C, ∇C, P, ∇P, ΔP, Q, ∇Q, ΔQ, H, N, ar, ap, bp, kp, aQ, bQ, kQ, χ, C0)
                # Compute hydrostatic pressure, principal stresses and deviatoric stress
                Π = -0.5*(σs[:,:,1] + σs[:,:,4])

                # Extend by periodic wrapping
                Π   = top_left_periodic_wrapping_matrix(Π,Π_top_left_PBC)
                C   = top_left_periodic_wrapping_matrix(C,C_top_left_PBC)
                σa_ = top_left_periodic_wrapping_matrix(σa,σa_top_left_PBC)
                V   = top_left_periodic_wrapping_vector_field(V,V_top_left_vector_field_PBC)

                # Here, we consider 4 strings. We draw 4 plots of the profiles inside each strings.
                fig2 = Figure(size = (500*sc, 500*sc))
                fig3 = Figure(size = (500*sc, 500*sc))
                fig4 = Figure(size = (500*sc, 500*sc))
                fig5 = Figure(size = (500*sc, 500*sc))
                fig6 = Figure(size = (500*sc, 500*sc))
                fig7 = Figure(size = (500*sc, 500*sc))
                figs = [fig2, fig3, fig4, fig5, fig6, fig7]
                fields        = [C, Π, σa_, V, S, M]
                type_of_field = ["scalar", "scalar", "scalar", "vector","scalar", "scalar"]
                field_names   = ["Density C", "Hydrostatic Pressure Π","Antisymmetric tensor σ_a","Tangential velocity","Nematic order","Polar order"]
                for n in 1:6
                    fig = figs[n]
                    # Draw figure corresponding to the profiles inside each string
                    if type_of_field[n]=="scalar"
                        field_profile = Compute_Scalar_Profile!(profiles,skeleton_paths,fields[n]);
                    elseif type_of_field[n]=="vector"
                        field_profile = Compute_Tangential_Profile!(profiles,skeleton_paths,fields[n]);
                    end
                    ax = Makie.Axis(fig[1, 1], title=@sprintf("Profiles --- %s", field_names[n]))
                    for m in 1:4
                        color_ = :black
                        label_ = "0"
                        if pcharges[m] > 0
                            color_ = :blue
                            label_ = "+1"
                        elseif pcharges[m] < 0
                            color_ = :red
                            label_ = "-1"
                        end
                        lines!(ax, profiles[m].*Δx .- 0.5*string_lengths[m], field_profile[m], color=color_, label=label_)
                        tightlimits!(ax)
                    end
                    # Add legend
                    axislegend(ax, position = :rt)
                    # Save fig* in dirf* with corresponding time.
                    save(string(dirf_profiles[n],@sprintf("%04i",i),".png"), fig)
                end
                =#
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
                contours, contour_paths = ExtractContour(simple_labels);
                perimeters, charges     = Defect_Perimeter_and_Charge(contour_paths,theta,"Nematic");
                defect_areas = perimeters.^(2) /(4*π);

                # Compute number of strings with +1, -1 and 0 charges
                ρQ_plus = sum(charges .== 0.5)  #/ (L^2);
                ρQ_min  = sum(charges .== -0.5) #/ (L^2);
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
                row = merge(row, (; rhoP = [ρP_], rhoplus = [ρP_plus], rhomin = [ρP_min], rho0 = [ρP_0], 
                                    Lmean = [Lmean], Lplus = [Lplus], Lmin = [Lmin], L0 = [L0],
                                    wmean = [wmean], wplus = [wplus], wmin = [wmin], w0 = [w0],
                                    P0 = [P0], S0 = [S0],
                                    Pmean = [P_mean], Smean = [S_mean], Pplus = [P_plus], Splus = [S_plus],
                                    Pmin = [P_min], Smin = [S_min] ))
            end

            if nematic_flag
                row = merge(row, (; rhoQ = [ρQ_], rhoplusQ = [ρQ_plus], rhominQ = [ρQ_min],
                                    Amean = [Amean], Aplus = [Aplus], Amin = [Amin] ))
            end

            # Append to an existing CSV file
            CSV.write(csv_path, row, append=true)
            # ------------------------------------------------------------------------------------------------------- #
            # ----------------------------------------- PLOT ISOLATED DEFECTS --------------------------------------- #
            # ------------------------------------------------------------------------------------------------------- #
            if draw_mask_flag
                # Draw figure corresponding to the mask
                fig1       = Figure(size = (1000*sc, 1000*sc))
                ax1        = Makie.Axis(fig1[1,1], xlabel = "x", ylabel = "y", aspect = DataAspect())
                h1         = heatmap!(ax1, M[Nx:2*Nx,1:Ny]+skeletons[Nx:2*Nx,1:Ny], colormap=:YlOrRd_9, colorrange = (0,maximum(contours)))
                
                for i in 1:10:Ny
                    vlines!(ax1, i, color=:black, linewidth=0.5)
                end
                for j in 1:10:Ny
                    hlines!(ax1, j, color=:black, linewidth=0.5)
                end
                # Add nematic field
                Colorbar(fig1[1, 2], h1, colorrange=(0,maximum(contours)))
                # Axis layout
                tightlimits!(ax1)
                hideydecorations!(ax1)
                hidexdecorations!(ax1)
                # Save fig* in dirf* with corresponding time.
                save(string(dirf,@sprintf("%04i",i),".png"), fig1)
            end
        end
    end
end


# ------------------------------------------------------------------------------------------------------- #
# -------------------------------------- MAIN FUNCTION FOR ANALYSIS ------------------------------------- #
# ------------------------------------------------------------------------------------------------------- #
curr_dir = string(@__DIR__)

# Loop over all simulations and perform defect analysis

for i in [12]
    fpath = curr_dir*"/Data/"*string(i)
    if isdir(fpath)
        #try
            defect_analysis(i, options)
        #=catch
            println("Error in defect_analysis for simulation index: ", i)
           continue
        end=#
    end
end

# ------------------------------------------------------------------------------------------------------- #
# ---------------------------------------- AVERAGE DATA ANALYSIS ---------------------------------------- #
# ------------------------------------------------------------------------------------------------------- #
# Produce an output file with the average defect properties. 
# It averages over time the Defect_properties.csv file, then merges them with the original data frame.
output_path = curr_dir*"/Average_defect_properties.csv"
param_df    = df

# Remove file if it exists and overwrite it
isfile(output_path) && rm(output_path)
# Build column names
header = []
if options["polar_flag"]
    append!(header, ["rhoP", "rhoplus", "rhomin", "rho0", "Lmean", "Lplus", "Lmin", "L0", "wmean", "wplus", "wmin", "w0", 
                     "P0", "S0", "Pmean", "Smean", "Pplus", "Splus", "Pmin", "Smin"])
end
if options["nematic_flag"]
    append!(header, ["rhoQ", "rhoplusQ", "rhominQ", "Amean", "Aplus", "Amin"])
end
# Create empty DataFrame and initialize header
param_line  = names(param_df)[1:end]
header_line = permutedims(vcat(param_line, header))
try
    CSV.write(output_path, Tables.table(header_line), writeheader=false)
    println("CSV file created: ", output_path)
catch
    println("Error writing header to CSV file: ", output_path)
    exit(1)
end

# Compute the average properties of the strings over the last K snapshots.
for i in 1:N_sim
    fpath = curr_dir*"/Figures/"*string(i)
    if isdir(fpath)
        try
            file_df = CSV.read(fpath*"/Defect_properties.csv",header=false,delim=',',skipto=2,types=Float64,DataFrame)
            average_defect_properties(i, file_df, param_df, output_path, K)
        catch
            println("Error in average_defect_properties for simulation index: ", i)
            continue
        end
    end
end