# The limits of scaling in aggregation-driven patterning of cell collectives

This repository contains code and data linked to the manuscript 'The limits of scaling in aggregation-driven patterning of cell collectives' by Zhao, Rombouts, Stokkermans, Erzberger and Aulehla, Proceedings of the National Academy of Sciences, 2026

Link to article: [https://www.pnas.org/doi/10.1073/pnas.2617301123](https://www.pnas.org/doi/10.1073/pnas.2617301123)

For remarks or questions regarding the code, you can contact [Jan Rombouts](mailto:jan.rombouts@ulb.be).


# What is in this repository?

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

# Links to other materials

The raw imaging data is available on the BioImage Archive: [https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD3927](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD3927). 

An additional data repository containing the output of the simulations (parameter scans), as well as the cell position data obtained from the segmentation of the images, and cell tracks for a few experiments, is available at BioStudies: [https://www.ebi.ac.uk/biostudies/studies/S-BSST3378](https://www.ebi.ac.uk/biostudies/studies/S-BSST3378)
