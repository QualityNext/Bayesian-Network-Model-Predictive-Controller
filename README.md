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
Folder Link: https://drive.google.com/drive/folders/1RYNI4KBdlgy7hmsjsT968XeEPha8Ei1Q?usp=sharing

# Project Description:

The aim of this project is to manage power distribution between a lithium-ion battery and a supercapacitor in a commercial electric vehicle (EV). For personal EVs used in smooth daily commutes, the battery rarely experiences severe power spikes, so adding a supercapacitor typically offers limited value. However, commercial EVs like buses, minivans, and trucks undergo frequent stop-and-go driving and hard accelerations, making a supercapacitor valuable for absorbing sudden surges and protecting the main battery.

In this project, we built a Bayesian Network Model Predictive Controller (BN-MPC) trained on real-world EV driving data to balance power between the battery and supercapacitor over a 5-second look-ahead horizon. By combining an asymmetric probability lookup with a deadband cost function (`[-10, +25] kW`), the controller lets the battery handle mild cruising while keeping supercapacitor energy in reserve for true power spikes.

Evaluated across 36 unseen test trips against a reactive rule-based baseline, the BN-MPC delivered clear physical gains for the exact same driving runs:
* **Lower peak battery power (`229.60 kW` → `202.93 kW`, down 11.62%):** Shaving 26.67 kW off the worst acceleration spikes directly lowers extreme current surges, reducing mechanical and thermal stress on the cells.
* **Lower RMS battery power (`32.02 kW` → `29.56 kW`, down 7.67%):** A lower sustained effective load means less continuous internal heat generation ($I^2R$ losses) over the same trip, translating to gentler day-to-day aging.
* **Long-term commercial savings:** By reducing peak stress and thermal wear to avoid a mid-life battery replacement while capturing additional regenerative braking energy, a high-utilization commercial fleet can achieve an estimated **₹5.6–9.0 lakh in net savings per vehicle over 8 years**. 
