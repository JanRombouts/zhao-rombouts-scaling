# List of parameter scans

Each run has a number of the form B2_{number}{suffix}. These numbers are just for our internal reference. For each run, we have a parameter file in csv format, a Python script that runs simulations for a single parameter set (one row of the parameter file), and an analysis script. Both the run and analysis scripts take a command line argument, an integer that denotes which line of the parameter file is to be used. 

You may need to adapt the paths to load the necessary python files. 

- Run B2_19b was used for Fig. 3C: simulations on a 500µm disk with varying initial densities
- Run B2_18b was used for Fig. 4A, B: Simulations for varying disk sizes for a fixed time, to compare with experimental data of Fig. 1
- Run B2_15c was used for Fig. 4E: long-time simulations for varying disk sizes, to see how the proportion of polarized disks changes over time. 
- Run B2_22c was used for Fig. 4F and supplemental figure S14, to see how the fraction of polarized disks changes as a function of both system size and simulation time. 
