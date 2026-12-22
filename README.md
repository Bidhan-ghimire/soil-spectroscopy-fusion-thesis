# Soil spectroscopy sensor fusion for nutrient prediction (MS thesis)

[![GitHub clones since tracking began](https://raw.githubusercontent.com/Bidhan-ghimire/Bidhan-ghimire/engagement/soil-spectroscopy-fusion-thesis/clones.svg)](https://github.com/Bidhan-ghimire/Bidhan-ghimire/tree/engagement/soil-spectroscopy-fusion-thesis)
[![Unique cloners over 14 days](https://raw.githubusercontent.com/Bidhan-ghimire/Bidhan-ghimire/engagement/soil-spectroscopy-fusion-thesis/cloners.svg)](https://github.com/Bidhan-ghimire/Bidhan-ghimire/tree/engagement/soil-spectroscopy-fusion-thesis)
[![Repository views since tracking began](https://raw.githubusercontent.com/Bidhan-ghimire/Bidhan-ghimire/engagement/soil-spectroscopy-fusion-thesis/views.svg)](https://github.com/Bidhan-ghimire/Bidhan-ghimire/tree/engagement/soil-spectroscopy-fusion-thesis)
[![I used this research](https://raw.githubusercontent.com/Bidhan-ghimire/Bidhan-ghimire/engagement/soil-spectroscopy-fusion-thesis/used.svg)](https://github.com/Bidhan-ghimire/Bidhan-ghimire/issues/1#issuecomment-7968587262 "Add a public thumbs-up reaction to this project's comment")

This repository contains code and notebooks for my MS thesis on spectroscopic sensor data fusion to improve soil nutrient prediction using Visible and Near-Infrared (VisNIR), Mid-Infrared (MIR), and X-ray Fluorescence (XRF) data.

## At a glance
- **HPC + parallel runs:** Some experiments use MPI parallel processing (`mpi4py`) to speed up repeated splits and multiple fusion configurations.
- **Where it was run:** Large runs were executed on the University of Nebraska-Lincoln Holland Computing Center (HCC).
- **Data access:** Raw data are not included. Request access by emailing Dr. Yufeng Ge (yge2@unl.edu).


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


## Repository layout
- `scripts/`: main Python scripts for the five fusion approaches
- `notebooks/`: supporting notebooks (autoencoder fusion and statistics/plots)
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


## Citation
Please cite the thesis (not this repository):

Ghimire, B. (2023). Spectroscopic sensor data fusion to improve the prediction of soil nutrient contents (Master’s thesis, University of Nebraska-Lincoln). DigitalCommons@University of Nebraska-Lincoln. https://digitalcommons.unl.edu/biosysengdiss/139/

A machine-readable citation is also provided in `CITATION.cff`.



