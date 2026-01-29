The Julia scripts in this folder are used to analyze topological defects in $2d$ nematopolar systems with periodic boundary conditions.

The folder contains:
- `Defect-Analysis.jl` : main script for data analysis.
- `DefectAnalysis-Utilities.jl`: Utiltities for defect segmentation and skeletonization.
- `Measure_Properties_Along_Strings.jl`: Specific utilities to compute stresses, forces, molecular fields in space.

## Data
Data must be organized into a Data folder, with numbered subfolders. The corresponding path must be
specified in `Defect-Analysis.jl`.
In the data folder, a data frame is also necessary to specify the parameters used in each simulation.
See Example_Data/ for an example.

## Output
The output is saved in an Output/ folder, with numbered subfolders. The corresponding path must be
specified in `Defect-Analysis.jl`.
The output measurements for the string properties are stored in a .csv file. The result
of string skeletonization and contour segmentation is also plotted.
See Example_Output/ for an example.

## How to run
`julia Defect-Analysis.jl`
