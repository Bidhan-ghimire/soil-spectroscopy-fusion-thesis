# Soil spectroscopy sensor fusion for nutrient prediction (MS thesis)

This repository contains code and notebooks for my MS thesis on spectroscopic sensor data fusion to improve soil nutrient prediction using Visible and Near-Infrared (VisNIR), Mid-Infrared (MIR), and X-ray Fluorescence (XRF) data.

## At a glance
- Parallel processing: Some experiments use MPI parallel runs via `mpi4py` to speed up repeated splits and multiple fusion configurations.
- Compute environment: Large experimental runs were executed on the University of Nebraska-Lincoln Holland Computing Center (HCC).
- Data: Raw data are not included. Data requests should be emailed to Dr. Yufeng Ge (yge2@unl.edu).

## Table of contents
- Project summary
- Fusion methods implemented
- Abstract
- Repository layout
- Data access
- Expected data folder structure
- Installation
- Running the code
- Parallel processing (MPI)
- Compute environment (UNL HCC)
- Results
- Reproducibility notes
- Acknowledgements
- Citation

## Project summary
Targets:
- Primary nutrients: Nitrogen (N), Phosphorus (P), Potassium (K)
- Secondary nutrients: Calcium (Ca), Magnesium (Mg)

Evaluation:
- Repeated train/test splits
- PLSR-based modeling with cross-validation for component selection (in applicable scripts)
- Metrics reported include R², RMSE, RPIQ, and bias (some scripts also compute CCC)

## Fusion methods implemented
This thesis evaluates five fusion approaches:
1. Low-level fusion: feature concatenation
2. Mid-level fusion: PCA feature extraction + modeling
3. Mid-level fusion: PLSR feature extraction + modeling
4. High-level fusion: simple averaging
5. High-level fusion: Granger–Ramanathan averaging (regression-based averaging of model predictions)

## Abstract
This study aims to advance the understanding and application of spectroscopic sensor data fusion for improving soil nutrient content predictions. In addition to presenting an extensive review of studies on spectroscopic sensor data fusion, a research investigation was conducted to assess the effectiveness of five fusion algorithms in predicting three primary nutrients (Nitrogen, Phosphorous, and Potassium) and two secondary nutrients (Calcium and Magnesium) in soil using Visible and Near-Infrared, Mid-Infrared, and X-ray Fluorescence data. Among the five fusion algorithms, one was a low-level fusion involving data concatenation. Two were mid-level fusions, incorporating feature extraction by applying (i) Principal Component reduction and (ii) Partial Least Squares reduction. The other two were high-level fusions, namely (i) Simple Averaging and (ii) Granger Ramanathan Averaging. The results indicate that low-level fusion may not be suitable for inherently incompatible data. Mid-level fusion improved the R² by 0.1–18%, RMSE by 0–8%, and RPIQ by 0–11.5%, while high-level fusion enhanced the R² by 0–12.5%, RMSE by 0–12%, and RPIQ by 2.3–13.4%, depending on the nutrients and fusion algorithms. Despite these improvements, predictions were only satisfactory for primary nutrients, and none of the algorithms could notably enhance predictions for Phosphorous. The study also finds that fusion algorithms do not significantly improve bias. The study provided evidence of improved prediction accuracy with data fusion, which can aid in delineating management zones for precision agriculture. It also encourages further research on novel approaches to sensor fusion and algorithms that can effectively handle nonlinearity introduced when combining heterogeneous sensors.

Keywords: Soil spectroscopy, Sensor fusion, Nutrient prediction, VisNIR, MIR, XRF

## Repository layout
- `scripts/`: main Python scripts for the five fusion approaches
- `notebooks/`: supporting notebooks (autoencoder fusion and statistics/plots)
- `config/`: configuration templates (paths and run settings)
- `data/`: not included in this repo (see Data access)
- `results/`: output tables and figures

## Data access
This repository does not include raw data files.

To request access to the dataset(s), please email:

Dr. Yufeng Ge  
yge2@unl.edu

## Expected data folder structure
After you obtain the data, place files like this:

- `data/VisNIR/VisNIR.csv`
- `data/MIR/MIR.csv`
- `data/XRF/Data.csv`
- `data/XRF/Main.csv`
- `data/XRF/Low.csv`
- `data/XRF/High.csv`
- `data/XRF/Light.csv`
- `data/Labdata/Labdata.csv`

## Installation
Recommended: Python 3.9+.

Install dependencies:

```bash
pip install -r requirements.txt
```


Notes:
- Some scripts use `mpi4py` for MPI parallel runs.
- The autoencoder notebook may require TensorFlow.


## Running the code

The exact script names may differ depending on how you organize the repository. Example commands if you follow the recommended naming:
```bash
python scripts/01_low_level_fusion.py
```

## Parallel processing (MPI)
Some experiments include a large number of independent runs, for example:
- repeated random train/test splits
- multiple sensor-group fusion configurations
- cross-validation inside PLSR to select the number of components
These runs are independent and can be parallelized efficiently. MPI (via mpi4py) is used in some scripts to distribute independent tasks across multiple processes.

Example MPI command:
```bash
mpirun -n 24 python scripts/05_high_level_gr_avg.py

```

## Compute environment

Large experimental runs for this thesis were executed on the University of Nebraska-Lincoln Holland Computing Center (HCC):

https://hcc.unl.edu/

Running the full set of splits and fusion configurations on a local machine may take substantially longer.

## Reproducibility notes
Common preprocessing steps used in the scripts include:
- converting values to numeric
- setting negative values to 0
- filling missing values with 0
- dropping columns that are entirely zero
- aligning all sensor tables by `Lab_ID`
- optional spectral averaging (binning) for VisNIR and MIR

Train/test splitting typically uses `train_test_split(..., random_state=iteration)` for repeated runs.

## Acknowledgements
Computational resources and support were provided by the University of Nebraska-Lincoln Holland Computing Center (HCC):
https://hcc.unl.edu/


## Citation

## Citation
Please cite the thesis (not this repository):

Ghimire, B. (2023). Spectroscopic sensor data fusion to improve the prediction of soil nutrient contents (Master’s thesis, University of Nebraska-Lincoln). DigitalCommons@University of Nebraska-Lincoln. https://digitalcommons.unl.edu/biosysengdiss/139/

A machine-readable citation is also provided in `CITATION.cff`.



