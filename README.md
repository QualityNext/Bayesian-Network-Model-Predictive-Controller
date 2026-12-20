# Folder Structure and dataset discussion:
## Folder Structure 
BN_MPC_EV_Project  
|  
|-- 01_raw_data <--This folder contains all the original data in .mat format.  
|-- 02_processed_data <--This folder contains all the data after converting them into .csv and data cleaning.  
|-- 03_notebooks <-- This folder contains all the .py scripts.  
|-- 04_models <-- Store the bn_power_predictor.pkl file the probabilistic graphical model created by training the Discrete Bayesian Network on the driving data. It contains the learned Conditional Probability Tables.  
|-- 05_results <-- Holds the output from the scripts.  
|-- Older_notebooks <-- Holds the .py script for training on symmetric bins (This was initially tried before moving on to asymmetric bins).  
|-- check_folders.py <-- This is a script created to do a sanaty check of the datacleaning process.  
|-- estimate_thermal_params.py <-- script that create the thermal_params.json. It calculates the thermal parameter required to compute the battery temperature.  
|-- README.md <-- Contains the details of the project.  
|-- Report.md <-- Contains only the result and discussion.  

## Dataset 
The dataset can be found online and belong to Stanford Energy Control Laboratory.  
The 01_raw_data & 02_processed_data is abailable below and was not uploaded to github because the file were too large.
