# This code contains utility functions for the analysis of defects in 2d nematic/polar fields.

#=
LIST OF FUNCTIONS:
    # Data wrapping (extension via periodicity):
        periodic_wrapping_matrix(M,M_PBC)
        top_left_periodic_wrapping_matrix(M,M_PBC)
        top_left_periodic_wrapping_vector_field(V,V_PBC)
    # Segmentation of string regions and boundaries:
        SortLabels_ConnectedComponents(labels,start_index::Int)
        Segment_Central_Region(M_PBC)
        DetermineComponents_WithHoles(labels)
        ExtractContour(labels)
    # Defect properties:
        Value_Order_Parameters(labels, M, S, Nstrings)
        Defect_Perimeter_and_Charge(contour_paths,theta,order::String)
        Defect_Area(labels, Nstrings)
    # String skeletonization:
        Skeletonize_Strings(labels, Nstrings)
        ExtractSkeletonPaths(skeleton, Nstrings)
        SkeletonPath_ShiftedStrings(skeleton_paths, Nstrings, shift::Int)
        Extract_ShiftedSkeletonMasks(skeleton_paths_shifted, Nstrings, w, h)
        String_Profiles_From_Skeletonization(skeleton_paths, labels)
    # Profile computations along strings:
        Compute_Scalar_Profile!(profile, skeleton_paths, field)
        Compute_Tangential_Profile!(profile, skeleton_paths, field)
        Compute_Normal_Profile!(profile, skeleton_paths, field)
=#


# --------------------------------------------------------------------------------------------- #
# --------------------------------- DATA WRAPPING TOOLS --------------------------------------- #
# --------------------------------------------------------------------------------------------- #

# Create a periodic wrapping of a 2d matrix over 9 quadrants.
#   X X X
#   X X X
#   x X X
# Returns a matrix of size [3w, 3h].
function periodic_wrapping_matrix(M,M_PBC) 
    w, h = size(M)
    @assert size(M_PBC) == (3*w, 3*h)
    # Copy M in all 9 quadrants
    for n in 0:2
        for m in 0:2
            M_PBC[n*w+1:(n+1)*w, m*h+1:(m+1)*h] .= M
        end
    end
    return M_PBC
end


# Create a periodic wrapping of a 2d matrix over 4 quadrants (top-left region):
#   X X 0
#   X X 0
#   0 0 0
# and discard the empty regions. Returns a matrix of size [2w, 2h].
function top_left_periodic_wrapping_matrix(M,M_PBC) 
    w, h = size(M)
    @assert size(M_PBC) == (2*w, 2*h)
    # Copy M in all 4 quadrants
    for n in 0:1
        for m in 0:1
            M_PBC[n*w+1:(n+1)*w, m*h+1:(m+1)*h] .= M
        end
    end
    return M_PBC
end


# Create a periodic wrapping of a 2d matrix over 4 quadrants (top-left region):
#   X X 0
#   X X 0
#   0 0 0
# and discard the empty regions. Returns a matrix of size [2w, 2h].
function top_left_periodic_wrapping_vector_field(V,V_PBC) 
    w, h, d = size(V)
    @assert size(V_PBC) == (2*w, 2*h, d)
    # Copy M in all 4 quadrants
    for n in 0:1
        for m in 0:1
            V_PBC[n*w+1:(n+1)*w, m*h+1:(m+1)*h,:] .= V
        end
    end
    return V_PBC
end


# Sort labels of connected components in a 2D matrix
# so that they are consecutive. The background is set to 0.
# [0, start_index, start_index+1, ...]
function SortLabels_ConnectedComponents(labels,start_index::Int)
    uniq_vals   = sort(unique(labels))
    if start_index == 1
        val_to_rank = Dict(val => (i==1) ? 0 : start_index-2+i for (i, val) in enumerate(uniq_vals))
    else
        val_to_rank = Dict(val => (i==1) ? 0 : start_index-2+i for (i, val) in enumerate(uniq_vals))
    end
    labels          = map(x -> val_to_rank[x], labels)
    return labels
end



# ---------------------------------------------------------------------------------------------- #
# -------------------------- SEGMENTATION OF STRING REGIONS AND BOUNDARIES --------------------- #
# ---------------------------------------------------------------------------------------------- #

# This function takes the masked region extended via periodicity, M_PBC,
# and segments it in the central region [w, 2w] x [h, 2h].
# To do so, it first finds the components crossing the following boundaries:
# right  → x=2w, y ∈ [0,3h]
# bottom → y=h,  x ∈ [w,2w]
# Then, it finds the components that are contained in the central region.
# Finally, it merges the two sets of components and removes the components crossing the boundary
# at the right (x=2w) and at the bottom (y=h), so to create a univocous representation
# of the segmented objects. 
function Segment_Central_Region(M_PBC)
    labels_PBC = ImageComponentAnalysis.label_components(M_PBC)
    w, h       = size(M_PBC).÷3

    # Identify which components cross the following boundaries:
    # right  → x=2w, y ∈ [0,3h]
    # bottom → y=h,  x ∈ [w,2w]
    right_boundary  = zeros(Int, 3*h)
    bottom_boundary = zeros(Int, w)
    for j in 1:3*h
        right_boundary[j]  = (labels_PBC[2*w,j] == labels_PBC[2*w+1,j]) ? labels_PBC[2*w,j] : 0
    end
    for i in 1:w
        bottom_boundary[i] = (labels_PBC[w+i,h]   == labels_PBC[w+i,h+1]  ) ? labels_PBC[w+i,h]   : 0
    end
    
    # Exclude those components crossing at the right and bottom boundaries. 
    # By periodicity, they have a counterpart crossing at the left and top boundary,
    # which is instead included in the segmentation. Our definition of right and
    # bottom boundaries prevents double counting and allows for a univocous representation
    # of components.
    excluded_components = unique!(vcat(right_boundary, bottom_boundary))
        
    # Find components that are contained in the central region [w, 2w] x [h, 2h].
    # The counting includes also components crossing at all boundaries.
    central_region_all = zeros(Int, w*h)
    for i in 1:w
        for j in 1:h
            central_region_all[w*(i-1)+j] = labels_PBC[w+i,h+j]
        end
    end
    central_components = unique(central_region_all)

    # Finally exclude components crossing at the right and bottom boundaries.
    filter!(x->x∉excluded_components, central_components)

    # Remove from segmentation all components that are not in the central_components list.
    for i in 1:3*w 
        for j in 1:3*h
            if labels_PBC[i,j] ∉ central_components
                labels_PBC[i,j] = 0
            end
        end
    end

    # After removing the excluded regions, connected components are located in the
    # top-left region [1, 2w] x [h+1, 3h]. We thus return the reduced array.
    return labels_PBC[1:2*w, h+1:3*h]
end


# This function determines which connnected components have
# holes in them by computing the Euler Characteristic of each region.
# It returns two arrays:
#   1. simple_labels → regions without holes
#   2. patchy_labels → regions with holes
function DetermineComponents_WithHoles(labels)
    w, h = size(labels)
    # Extract list of labels (excluding the background 0)
    label_list = unique(labels)
    label_list = label_list[label_list .!= 0]
    labels_with_holes = []

    for x in label_list
        # Create a mask for the current label
        region = (labels .== x)
        # Use the Euler Characteristics to compute the number of holes
        holes = 1-euler_characteristic(region)
        if holes > 0
            push!(labels_with_holes, x)
        end
    end

    # Create a mask for the labels with holes
    patchy_labels = zeros(Int, w, h)
    for i in 1:w 
        for j in 1:h
            if labels[i,j] ∈ labels_with_holes
                patchy_labels[i,j] = labels[i,j]
            end
        end
    end

    # Return both simple regions (no holes) and patchy regions (holes).
    simple_labels = labels-patchy_labels
    
    # We rearrange the labels so that they are consecutive as:
    # simple_labels = [0, 1, 2, ..., M]
    # patchy_labels = [0, M+1, M+2, ...]
    simple_labels = SortLabels_ConnectedComponents(simple_labels,1)
    M = maximum(simple_labels)
    patchy_labels = SortLabels_ConnectedComponents(patchy_labels,M+1)
    return simple_labels, patchy_labels
end

# Extract boundaries of connected components. Return the contour mask 
# and the traced paths as a dictionary associating each label to its boundary.
function ExtractContour(labels)
    w, h = size(labels)
    # Identify the boundaries of each connected component
    contour  = isboundary(labels, background=0)
    contour .= contour .* labels

    # We now trace the contours by following the 8-connected neighborhood
    # and creating a list of connected points.

    # Initialize a dictionary to store the traced contours. The dictionary
    # associates each label with an ordered list of tuples, representing the
    # contour path.
    contour_paths = Dict{Int, Vector{Tuple{Int, Int}}}()

    # Get unique values for the labels excluding the background (0).
    labels_ = sort(unique(labels))
    labels_ = labels_[2:end]

    # Define 8-connected neighborhood offsets. Note that the offsets are ordered
    # in counterclockwise way.
    # The first four offsets are for the N-S and E-W directions, while the last four
    # offsets are for the diagonal directions.
    offsets = [(0,1), (-1,0), (0,-1), (1,0), (1,1),
               (-1,1), (-1,-1), (1,-1), (1,1)]

    # Initialize a visited array to keep track of visited pixels
    visited = falses(w, h)

    # Draw the path associated with each label and add it to the contour_paths dictionary
    for x in labels_
        # Find starting point
        start = findfirst(I -> (contour[I] == x && !visited[I]), CartesianIndices(contour))
        if start === nothing
            continue
        end

        # Initialize the path and set the starting point
        path = Tuple{Int, Int}[]
        current = Tuple(start.I) # .I extracts coordinates from cartesian indices

        while true
            push!(path, current)
            visited[current...] = true
            found_next = false

            # Look at neighbors in 8-connected neighborhood.
            # First check the N-W-S-E directions.
            # If this fails, try NW-SW-SE-NE directions (diagonal).
            for (di, dj) in offsets
                ni, nj = current[1] + di, current[2] + dj
                # Check if the neighbor is an unvisited contour point
                if contour[ni, nj] == x && !visited[ni, nj]
                    current = (ni, nj)
                    found_next = true
                    break
                end
            end

            # If no unvisited neighbor found, we've reached the end
            if !found_next
                break
            end
        end

        # Close path
        push!(path, Tuple(start.I))

        # Associate path to traced dictionary for label x
        contour_paths[x] = collect(path)
    end

    return contour, contour_paths
end


#---------------------------------------------------------------------------------------------#
#------------------------------------ DEFECT PROPERTIES --------------------------------------#
#---------------------------------------------------------------------------------------------#


# Compute the polar and nematic order parameters associated with each label,
# including the background (0).
# M is the polar order parameter, S is the nematic order parameter.
function Value_Order_Parameters(labels, M, S, Nstrings)
    order_parameters = zeros(Nstrings+1,2);     # Row -> Defect; Column -> Polar (1), Nematic (2)

    # Loop through all labels including 0 (background)
    for Z in 0:Nstrings
    	order_parameters[Z+1,1] = sum(M[labels.==Z])./sum(labels.==Z); # Polar
    	order_parameters[Z+1,2] = sum(S[labels.==Z])./sum(labels.==Z); # Nematic
    end

    return order_parameters;
end

function Defect_Perimeter_and_Charge(contour_paths,theta,order::String)
    # Check order.
    # If order is well defined, set the variable p for modulo operations p*π
    # in the angle. 
    # For polar,   Δθ is cast into [-π,π]     → Modulo 2π → p=2
    # For nematic, Δθ is cast into [-π/2,π/2] → Modulo π  → p=1
    if order ∉ ["polar", "Polar", "nematic", "Nematic"]
        error("Order must be either polar or nematic")
    elseif order == "polar" || order == "Polar"
        p = 2
    else
        p = 1
    end

    # Extract the list of labels from the dictionary
    labels = collect(keys(contour_paths))
    # Initialize an array to store the perimeter of each defect
    defect_perimeters = zeros(length(labels))
    defect_charges    = zeros(length(labels))

    for Z in labels
        path = contour_paths[Z]
        if length(path) < 2
            continue
        end
        x0, y0 = path[1]
        next   = 2
        while next <= length(path)
            # Look at the next point along the path
            x1, y1 = path[next]
            # Extract the polar angles at the two points
            theta0 = theta[x0, y0]
            theta1 = theta[x1, y1]
            # Calculate the distance between consecutive points
            dx = x1 - x0
            dy = y1 - y0
            # Calculate the Euclidean distance
            dist = sqrt(dx^2 + dy^2)
            defect_perimeters[Z] += dist
            defect_charges[Z]    += rem(theta1-theta0, p*π, RoundNearest)
            # Update the previous point
            x0, y0 = x1, y1
            next  += 1
        end
    end
    defect_charges ./= (p*π)
    # Round to -1, 0, 1 for polar charges
    if p==2
        defect_charges .= -Int.(round.(defect_charges))
    # Else, round to -1/2, 0, 1/2 for nematic charges
    elseif p==1
        defect_charges .= -0.5*Int.(round.(defect_charges))
    end

    return defect_perimeters, defect_charges
end

# Compute the area associated with each label
function Defect_Area(labels, Nstrings)
    if Nstrings==0
       return []
    end
    defect_areas = zeros(Nstrings);

    # Loop through all labels excluding 0 (background)
    for Z in 1:Nstrings
    	defect_areas[Z] = count(==(Z), labels);
    end

    return defect_areas;
end



#---------------------------------------------------------------------------------------------#
#--------------------------------- COMPONENT SKELETONIZATION ---------------------------------#
#---------------------------------------------------------------------------------------------#

# Extract the skeletons of the strings. thinning() from Images.jl
# returns a binary image, so we multiply by the label to retain
# the information on which string it belongs to.
function Skeletonize_Strings(labels)
    w, h = size(labels)
    labels_list = unique(labels)
    # Initialize the skeleton
    skeletons = zeros(Int, w, h)

    # Iterate over each label
    for x in labels_list
        if x == 0
            continue
        end

        # Create a mask for the current label
        mask = (labels .== x)

        # Create a skeleton for the current label
        skeletons += x .* thinning(mask)
    end
    return skeletons
end

# Extract directed graph of the skeleton associated with a string.
# The parameter l corresponds to the additional number of pixels to
# be added to the two extremes of the skeleton. 
# For measuring the string length:                    l=0
# To build profiles of quantities along the skeleton: l>0
function ExtractSkeletonPaths(skeletons,l)
    w, h = size(skeletons)
    contour = zeros(Int, w, h)

    # Get unique values for the labels excluding the background (0).
    skeletons_ = sort(unique(skeletons))
    labels_    = skeletons_[2:end]

    # Initialize a dictionary to store the traced path. The dictionary
    # associates each label with an ordered list of tuples, representing the
    # contour path.
    skeleton_paths = Dict{Int, Vector{Tuple{Int, Int}}}()

    # Initialize array where we store the orientation of each skeleton
    orientation = zeros(Float64, length(labels_))

    # Define 8-connected neighborhood offsets.
    # The first four offsets are for the N-S and E-W directions, while the last four
    # offsets are for the diagonal directions.
    offsets = [(0,1), (-1,0), (0,-1), (1,0), 
               (-1,1), (-1,-1), (1,-1), (1,1)]

    for Z in labels_
        # Starting and final points
        start = nothing
        final = nothing
        # Flag to check if starting point was found
        start_was_found = false
        # Look for endpoints of skeletons in the bulk of the image
        for i in 2:w-1
            for j in 2:h-1
                if skeletons[i, j] != Z
                    continue
                end
                # Count the number of neighbors
                n_neighbors = sum([skeletons[i-1,j]>0,   skeletons[i+1,j]>0,   skeletons[i,j-1]>0,   skeletons[i,j+1]>0,
                                   skeletons[i-1,j-1]>0, skeletons[i+1,j-1]>0, skeletons[i-1,j+1]>0, skeletons[i+1,j+1]>0])
                # If there is only one neighbor, we found an endpoint.
                if n_neighbors==1
                    # The first endpoint found is the starting point
                    if start_was_found==false
                        start = Tuple(CartesianIndex(i, j))
                        start_was_found = true
                    # The second endpoint found is the final point
                    else
                        final = Tuple(CartesianIndex(i, j))
                    end
                end
                # Once the starting and ending point are found, break the loops
                if start !== nothing && final !== nothing
                    break
                end
            end
        end

        # We now add extra pixels to the skeleton to extend it beyond the endpoints.
        dx = final[1]-start[1]
        dy = final[2]-start[2]
        ds = sqrt(dx^2 + dy^2)
        # First, store the orientation of the skeleton 
        orientation[Z] = atan(dy + 1.e-6, 1.0*dx)

        if (l==0)
            start_new = start
        else
            # Convert distances to integers in pixels
            dx_pix = round(Int, l*dx/ds)    # Number of additional pixels along x
            dy_pix = round(Int, l*dy/ds)    # Number of additional pixels along y
            # Define the new start and final points accordingly
            start_new = Tuple([round(Int, start[1] - dx_pix), round(Int, start[2] - dy_pix)])
            final_new = Tuple([round(Int, final[1] + dx_pix), round(Int, final[2] + dy_pix)])
            p0 = [start, final]
            p1 = [start_new, final_new]
            # We implement the Bresenham algorithm to draw a line between the two points
            dx = abs(dx_pix)    # Total absolute distance to run along x
            dy = abs(dy_pix)    # Total absolute distance to run along y
            # Perform the extension operation twice: around (start) and around (final):
            for n in 1:2
                x0, y0 = p0[n]
                x1, y1 = p1[n]
                # Determine the sign of Δx=(x0-x1) and Δy=(y0-y1)
                sx = x0 < x1 ? 1 : -1
                sy = y0 < y1 ? 1 : -1
                # Initialize the error term: (half the distance to run along the longest axis)
                err = (dx > dy ? dx : -dy) / 2

                # Visit pixels between (x0,y0) and (x1,y1)
                while true
                    # Set the skeleton label of the new pixel to Z
                    skeletons[x0, y0] = Z
                    # If the new pixel is the final point, break the loop
                    (x0 != x1 || y0 != y1) || break
                    # Update the error term
                    e2 = err
                    # Based on the error, move along x and/or y
                    if e2 > -dx
                        err -= dy
                        x0 += sx
                    end
                    if e2 < dy
                        err += dx
                        y0 += sy
                    end
                end
            end    
        end  


        # We now trace the path by following the 8-connected neighborhood
        # and creating a list of connected points.

        # Initialize a visited array to keep track of visited pixels
        visited = falses(w, h)

        # Initialize the path and set the starting point
        path    = Tuple{Int, Int}[]
        current = start_new

        while true
            push!(path, current)
            visited[current...] = true
            found_next = false

            # Look at neighbors in 8-connected neighborhood.
            # First check the N-W-S-E directions.
            # If this fails, try NW-SW-SE-NE directions (diagonal).
            for (di, dj) in offsets
                ni, nj = current[1] + di, current[2] + dj
                # Check if the neighbor is an unvisited skeleton point
                if skeletons[ni, nj] == Z && !visited[ni, nj]
                    current = (ni, nj)
                    found_next = true
                    break
                end
            end

            # If no unvisited neighbor found, we've reached the end
            if !found_next
                break
            end
        end

        # Associate path to traced dictionary for label x
        skeleton_paths[Z] = collect(path)
    end

    return skeleton_paths, orientation
end


# Extract the skeletons of the strings and shift it along 
# the (locally) normal direction, obtaining two skeleton paths (above and below).
# This allows us to track profiles just next to the string.
function SkeletonPath_ShiftedStrings(skeleton_paths, pixel_shift)
    labels = collect(keys(skeleton_paths))

    # Initialize empty shifted skeleton paths
    shifted_skeleton_paths_above = Dict{Int, Vector{Tuple{Int, Int}}}()
    shifted_skeleton_paths_below = Dict{Int, Vector{Tuple{Int, Int}}}()

    for Z in labels
        # String path
        path = skeleton_paths[Z]
        if length(path) < 2
            continue
        end

        # Initialize adjacent shifted paths
        path_above    = Tuple{Int, Int}[]
        path_below    = Tuple{Int, Int}[]
        
        # Individuate the starting point and
        # set the profile to s=0 there.
        x0, y0 = path[1]
        next   = 2  # Next entry in the path
        comp   = 7  # Shifted distance for normal vector computation
        while comp <= length(path)
            # Look at the next point along the path
            x1, y1 = path[comp]
            # Calculate the distance between current point and the next point
            dx = x1 - x0
            dy = y1 - y0
            # Calculate the Euclidean distance
            ds = sqrt(dx^2 + dy^2)
            # Compute the normal vector components (multiplied by pixel_shift)
            nx = pixel_shift*(-dy)/ds
            ny = pixel_shift*dx/ds
            # Determine the shifted point (rounded to nearest integer)
            x_above = round(Int, 0.5*(x1+x0) + nx)
            y_above = round(Int, 0.5*(y1+y0) + ny)
            x_below = round(Int, 0.5*(x1+x0) - nx)
            y_below = round(Int, 0.5*(y1+y0) - ny)
            # Append the shifted points to the respective paths
            push!(path_above, (x_above, y_above))
            push!(path_below, (x_below, y_below))

            # Update the previous point
            x0, y0 = path[next]
            next  += 1
            comp  += 1
        end

        # Store the shifted paths in the dictionaries
        shifted_skeleton_paths_above[Z] = collect(path_above)
        shifted_skeleton_paths_below[Z] = collect(path_below)
        # Reset current paths for the next label
        empty!(path_above)
        empty!(path_below)
    end

    return shifted_skeleton_paths_above, shifted_skeleton_paths_below
end

# Obtain the skeleton mask associated to a skeleton path.
function Extract_ShiftedSkeletonMasks(skeleton_paths, simple_labels)
    w, h = size(simple_labels)
    labels = collect(keys(skeleton_paths))
    mask = zeros(Int, w, h)
    for Z in labels
        path = skeleton_paths[Z]
        @inbounds for (i, j) in path
            mask[i, j] = Z
        end
    end
    
    return mask
end


# Extract the profile of each string from its skeleton path.
# By profile, we mean the curvilinear coordinate s along the string,
# starting from one endpoint and going to the other.
# This also allows us to compute the total length of each string.
# Finally, look at the midpoint width of the string (in the orthogonal
# direction with respect to the string orientation).
function String_Profiles_From_Skeletonization(skeleton_paths, labels)
    # Extract the list of labels from the dictionary
    labels_list = collect(keys(skeleton_paths))
    K           = length(labels_list)

    # Initialize an array to store the length of each string defect
    string_length = zeros(length(labels_list))
    string_width  = zeros(length(labels_list))
    profiles      = [Float64[] for _ in 1:K]

    for Z in labels_list
        path = skeleton_paths[Z]
        # Curvilinear coordinate along the string
        s    = 0.0
        if length(path) < 2
            continue
        end
        # Initialize the profile. Individuate the starting point and
        # set the profile to s=0 there.
        x0, y0 = path[1]
        push!(profiles[Z],s)
        next   = 2  # Next entry in the path
        while next <= length(path)
            # Look at the next point along the path
            x1, y1 = path[next]
            # Calculate the distance between consecutive points
            dx = x1 - x0
            dy = y1 - y0
            # Calculate the Euclidean distance
            dist = sqrt(dx^2 + dy^2)
            # Update curvilinear coordinate and push it to the profile
            s   += dist
            push!(profiles[Z],s)
            # Update the previous point
            x0, y0 = x1, y1
            next  += 1
        end

        # The total length of the string corresponds to the final value of s
        string_length[Z] = s

        # Compute string width. First, determine the 
        # position of the extremes of the string and its midpoint (pixel coordinate).
        xs, ys = path[1]
        xf, yf = path[end]
        xm, ym = round(Int, 0.5*(xs+xf)), round(Int, (0.5)*(ys+yf))
        # Determine the normal vector to the orientation of the string.
        vx, vy = xf-xs, yf-ys
        nx, ny = -vy/sqrt(vx^2+vy^2), vx/sqrt(vx^2+vy^2)

        endpoints = zeros(Int, 2, 2)  # Store the two endpoints of the width measurement

        # Set a maximum number of steps to run along (nx, ny)
        Δx = round(Int, 0.5*abs(nx)*1000)    # Total maximum distance to run along x
        Δy = round(Int, 0.5*abs(ny)*1000)    # Total maximum distance to run along y

        # Perform the extension operation twice: in the positive 
        # and negative directions of the normal vector
        for n in 1:2
            x0, y0 = xm, ym   # Starting point is the midpoint of the string
            # Determine the sign of the steps along x and y
            sx = nx*(-1)^n < 0 ? -1 : 1
            sy = ny*(-1)^n < 0 ? -1 : 1
            # Define the error for the Bresenham algorithm
            err = (Δx > Δy ? Δx : -Δy) / 2

            while true
                # If the new pixel is outside the string, break the loop
                if labels[x0, y0] != Z
                    break
                end
                # Update the error term
                e2 = err
                # Based on the error, move along x and/or y
                if e2 > -Δx
                    err -= Δy
                    x0 += sx
                end
                if e2 < Δy
                    err += Δx
                    y0 += sy
                end
            end
            # Store the endpoints
            endpoints[n,:] = [x0, y0]
        end        

        # Compute the width as the distance between the two endpoints
        string_width[Z] = sqrt((endpoints[1,1]-endpoints[2,1])^2 + (endpoints[1,2]-endpoints[2,2])^2)
    end

    return profiles, string_length, string_width
end



#---------------------------------------------------------------------------------------------#
#----------------------------- COMPUTE PROFILES ALONG EACH STRING ----------------------------#
#---------------------------------------------------------------------------------------------#

# We build a profile of a scalar field along each string.
# profile  : curvilinear coordinates along the string
# y_values : values of the scalar field at each point of the profile
function Compute_Scalar_Profile!(profile, skeleton_paths, field)
    # Extract the list of labels from the dictionary
    labels = collect(keys(skeleton_paths))
    K      = length(labels)
    # Initialize the array of y_values for the scalar field over the profile.
    y_values = [Float64[] for _ in 1:K]

    for Z in labels
        path = skeleton_paths[Z]
        if length(path) < 2
            continue
        end
        # Initialize the profile. Individuate the starting point and
        # set the profile to s=0 there.
        x0, y0 = path[1]
        push!(y_values[Z], field[x0,y0])
        next   = 2  # Next entry in the path
        while next <= length(path)
            # Look at the next point along the path
            x1, y1 = path[next]
            push!(y_values[Z],field[x1,y1])
            # Update the previous point
            x0, y0 = x1, y1
            next  += 1
        end
    end

    return y_values
end

# We build a profile of a vector field along each string by projecting
# it tangentially to the string.
# profile  : curvilinear coordinates along the string
# y_values : values of the projected field at each point of the profile
function Compute_Tangential_Profile!(profile, skeleton_paths, field)
    # Extract the list of labels from the dictionary
    labels = collect(keys(skeleton_paths))
    K      = length(labels)
    # Initialize the array of y_values for the scalar field over the profile.
    y_values = [Float64[] for _ in 1:K]

    for Z in labels
        path = skeleton_paths[Z]
        if length(path) < 2
            continue
        end
        # Initialize the profile. Individuate the starting point and
        # set the profile to s=0 there.
        x0, y0 = path[1]
        next   = 2  # Next entry in the path
        while next <= length(path)
            # Look at the next point along the path
            x1, y1 = path[next]
            # Calculate the distance between consecutive points
            dx = x1 - x0
            dy = y1 - y0
            # Calculate the Euclidean distance
            ds = sqrt(dx^2 + dy^2)
            push!(y_values[Z],field[x1,y1,1]*dx/ds+field[x1,y1,2]*dy/ds)
            # Update the previous point
            x0, y0 = x1, y1
            next  += 1
        end
        # Repeat the last value to match the profile length
        push!(y_values[Z],y_values[Z][end]) 
    end

    return y_values
end


# We build a profile of a vector field along each string by projecting
# it normally to the string.
# profile  : curvilinear coordinates along the string
# y_values : values of the projected field at each point of the profile
function Compute_Normal_Profile!(profile, skeleton_paths, field)
    # Extract the list of labels from the dictionary
    labels = collect(keys(skeleton_paths))
    K      = length(labels)
    # Initialize the array of y_values for the scalar field over the profile.
    y_values = [Float64[] for _ in 1:K]

    for Z in labels
        path = skeleton_paths[Z]
        if length(path) < 2
            continue
        end
        # Initialize the profile. Individuate the starting point and
        # set the profile to s=0 there.
        x0, y0 = path[1]
        next   = 2  # Next entry in the path
        comp   = 7  # Shifted distance for normal vector computation
        while next <= length(path)
            # Look at the next point along the path
            x1, y1 = path[comp]
            # Calculate the distance between consecutive points
            dx = x1 - x0
            dy = y1 - y0
            # Calculate the Euclidean distance
            ds = sqrt(dx^2 + dy^2)
            push!(y_values[Z],field[x1,y1,1]*(-dy)/ds+field[x1,y1,2]*dx/ds)
            # Update the previous point
            x0, y0 = path[next]
            next  += 1
            comp  += 1
        end
        # Repeat the last value to match the profile length
        push!(y_values[Z],y_values[Z][end]) 
    end

    return y_values
end



#---------------------------------------------------------------------------------------------#
#----------------------------------- AVERAGE PROPERTIES --------------------------------------#
#---------------------------------------------------------------------------------------------#


# Determine the average defect properties from the data frame of defect properties over time.
# idx:         Simulation index
# file_df:     DataFrame containing the defect properties over time
# param_df:    DataFrame containing the parameters of the simulation
# output_file: Path to the output file
# K:           Number of snapshots over which we perform the average
function average_defect_properties(idx, file_df, param_df, output_file, K)
    ncols = length(file_df[1,:])-1
    avg_properties = zeros(ncols)
    # Store all parameters in a single array
    params = vcat(Array(param_df[idx,:]))


    # Compute the average over K snapshots. Exclude column i=1 (time)
    for i in 1:ncols
        avg_properties[i] = mean(file_df[end+1-K:end,i+1])
    end
    # Produce the output line for the output file
    output_line = Tables.table( permutedims(vcat(params, avg_properties)) )
    CSV.write(output_file, output_line, append=true)
end

