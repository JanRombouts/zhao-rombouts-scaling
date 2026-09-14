# The limits of scaling in aggregation-driven patterning of cell collectives

This repository contains code and data linked to the manuscript 'The limits of scaling in aggregation-driven patterning of cell collectives' by Zhao, Rombouts, Stokkermans, Erzberger and Aulehla (2026)

Preprint:[![bioRxiv](https://img.shields.io/badge/bioRxiv-10.64898/2026.03.27.714601-green)](https://doi.org/10.64898/2026.03.27.714601)

For remarks or questions regarding the code, you can contact [Jan Rombouts](mailto:jan.rombouts@ulb.be).

# What is in this folder?

## Python scripts
- nlpde_solver contains the code that we used to simulate the nonlocal advection-diffusion equation. In this file, solver classes are defined that are then used in the notebooks
- nlpde_utils contains a number of helper functions that are used in multiple notebooks and scripts
- the folder parameter_scans contains the Python scripts we used on the high performance computing cluster as well as csv files with parameters used. This folder also contains a markdown file with an explanation of which script was used for which type of parameter scan. These files are mostly included for inspection.

## Data
The folder 'data' contains the processed data necessary to run the notebooks (not all data of the paper is contained here). In particular, it contains T+ cell density profiles for circular wells and micropatterned disks, and for a single large rectangular well. 

This folder also contains example simulation data, which we use in the notebook that explains how simuilations were processed. 

Finally one CSV file that resulted from the cell segmentation is contained, which is used in the notebook demonstrating how denisty profiles were computed. 

## Jupyter notebooks

The notebooks contain the essential information to reproduce the results in the paper. An explanation of what each notebook does can be found in the notebook itself. 

