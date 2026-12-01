# Localization of the Seizure Onset Zone from sEEG

**Authors** — Morris Boadu, Md Mostafijur Rahman, and Subhajit Chakrabarty  
**Institution** — Louisiana State University Shreveport  
**Course** — CSC 667, Introduction to Machine Learning

This project compares ten machine learning models for identifying bipolar stereo-electroencephalography (sEEG) channels associated with the seizure onset zone (SOZ). The models use features from recordings aligned to an annotated seizure onset. The evaluation measures how well each model ranks and classifies channels from patients held out during training.

## Dataset

The study uses version **1.1.3** of the Hospital of the University of Pennsylvania (HUP) iEEG Epilepsy Dataset. [OpenNeuro ds004100](https://openneuro.org/datasets/ds004100/versions/1.1.3)

| Quantity | Reported study cohort |
|---|---:|
| Patients | 35 |
| Ictal seizure recordings | 133 |
| Observations | 13,493 |
| SOZ observations | 1,461 (10.8%) |
| Non-SOZ observations | 12,032 |
| Model input features | 18 |

An observation is one bipolar channel in one seizure. A bipolar pair is labeled SOZ when either contact has an SOZ annotation in the dataset.

## Processing and evaluation

1. **Select the cohort.** Read BIDS participant and recording metadata. Select sEEG patients with local ictal recordings, SOZ annotations in the first run's channel sidecar, and sampling rates of at least 500 Hz across their available ictal sEEG runs.
2. **Preprocess the recordings.** Keep good depth contacts and exclude configured scalp and ECG channels. Crop around annotated onset, apply a 0.5 Hz high-pass filter and 60, 120, and 180 Hz notch filters where below Nyquist, and remove contacts with unusually low or high baseline variability. Subtract adjacent contacts along each electrode shaft to form bipolar channels.
3. **Extract features.** Compare a baseline window (−60 to −10 seconds) with the onset window (0 to +10 seconds). Compute six band-power changes (delta, theta, alpha, beta, gamma, high gamma), a line-length change, a high-to-low frequency energy-ratio change, and the delay to a sustained line-length increase. The delay search spans −10 to +30 seconds around annotated onset. Add a robust within-seizure z-score for each of the nine base features.
4. **Hold out one patient at a time.** With 35 patients, each outer fold trains on 34 and scores the remaining patient. All rows from a given patient stay together. The primary evaluation fits the scaler and applies SMOTE-Tomek only during training. An inner patient-grouped grid search selects hyperparameters by average precision. An ROC-based decision threshold is chosen from grouped out-of-fold scores on the outer training patients and applied to the held-out patient.
5. **Measure performance.** Pool the held-out predictions for sample-level metrics. Average scores across seizures for each patient's channel-level analysis. Whole-cohort scaling and resampling in exploratory plots and whole-cohort model refits for interpretation are separate from the held-out predictions.

## Windows setup

### 1. Create the Python environment

Install 64-bit Python 3.11 and Visual Studio Code with the Microsoft Python and Jupyter extensions. Open PowerShell in the repository root, the folder containing this README. Check that the Python launcher can find 3.11, then create the environment and install the packages.

```powershell
py -3.11 --version
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

The commands use the virtual environment's interpreter directly, so PowerShell activation is optional. The historical Python metadata lists 3.11.6 and 3.11.9. The direct dependency pins distinguish versions recorded in the archive from versions first verified during publication preparation. The file does not lock transitive dependencies. [Dependency versions](requirements.txt)

### 2. Download and configure the dataset

1. Open the versioned dataset page and use **Download**. Keep the downloaded BIDS directory outside this repository. [OpenNeuro ds004100 v1.1.3](https://openneuro.org/datasets/ds004100/versions/1.1.3/download)
2. Find the folder containing `participants.tsv` and the `sub-*` directories. Ictal sEEG files are under `sub-*/ses-*/ieeg/`. For each selected run, keep the actual `*_ieeg.edf` recording and the matching `*_ieeg.json`, `*_channels.tsv`, and `*_events.tsv` sidecars. The notebooks require EDF binaries. A source checkout may contain placeholders.
3. In the same PowerShell window, enter your actual dataset path when prompted, then launch VS Code from the configured shell.

```powershell
$env:SEEG_PROJECT_DIR = (Get-Location).Path
$datasetPath = Read-Host 'Enter the directory containing participants.tsv'
$env:DS004100_DIR = (Resolve-Path -LiteralPath $datasetPath -ErrorAction Stop).Path
Test-Path -LiteralPath (Join-Path $env:DS004100_DIR 'participants.tsv')
code .
```

The path check should return `True`. If VS Code was already open without these variables, close it and launch it again from the configured PowerShell window before starting kernels. If PowerShell cannot find `code`, make the VS Code command available on your PATH and open a new configured shell. `SEEG_PROJECT_DIR` sets the repository and output root. When omitted, the notebooks use the kernel working directory, or its parent when the working directory is `notebooks/`. `DS004100_DIR` is required.

### 3. Run the notebooks in order

Open each notebook in VS Code, choose **Select Kernel → Python Environments**, select the repository's `.venv` interpreter, and click **Run All**. Start with a fresh output directory to avoid reusing a feature cache or predictions from a different run. Keep the default `USE_ALL_SEEG = True` and check that Part 2 reports 35 eligible patients and 133 recordings. Part 6 should report 13,493 observations and 18 features.

| Order | Model | Notebook |
|---:|---|---|
| 1 | Logistic Regression | [CSC667_LogReg_SOZ_SEEG_final.ipynb](notebooks/CSC667_LogReg_SOZ_SEEG_final.ipynb) |
| 2 | Linear Discriminant Analysis (LDA) | [CSC667_LDA_SOZ_SEEG.ipynb](notebooks/CSC667_LDA_SOZ_SEEG.ipynb) |
| 3 | Gaussian Naive Bayes | [CSC667_GaussianNB_SOZ_SEEG.ipynb](notebooks/CSC667_GaussianNB_SOZ_SEEG.ipynb) |
| 4 | K-Nearest Neighbors (KNN) | [CSC667_KNN_SOZ_SEEG.ipynb](notebooks/CSC667_KNN_SOZ_SEEG.ipynb) |
| 5 | Support Vector Machine (Nyström RBF and linear SVM) | [CSC667_SVM_SOZ_SEEG.ipynb](notebooks/CSC667_SVM_SOZ_SEEG.ipynb) |
| 6 | Decision Tree | [CSC667_DecisionTree_SOZ_SEEG.ipynb](notebooks/CSC667_DecisionTree_SOZ_SEEG.ipynb) |
| 7 | Random Forest | [CSC667_RandomForest_SOZ_SEEG.ipynb](notebooks/CSC667_RandomForest_SOZ_SEEG.ipynb) |
| 8 | Extra Trees | [CSC667_ExtraTrees_SOZ_SEEG.ipynb](notebooks/CSC667_ExtraTrees_SOZ_SEEG.ipynb) |
| 9 | Gradient Boosting | [CSC667_GradientBoosting_SOZ_SEEG.ipynb](notebooks/CSC667_GradientBoosting_SOZ_SEEG.ipynb) |
| 10 | AdaBoost | [CSC667_AdaBoost_SOZ_SEEG.ipynb](notebooks/CSC667_AdaBoost_SOZ_SEEG.ipynb) |

The first five run in this order so comparison sections can find earlier predictions. The tree models can run in any order after those. Logistic Regression and Decision Tree enable a separate 100-shuffle permutation test by default. It adds runtime and is separate from the main evaluation.

## Outputs and archived performance

Runs generate `features_taskA.csv`, model-specific `*_predictions.csv` and `*_ez_scores.csv` files, and in some notebooks fold summaries, comparison tables, and figures. These are written under `outputs/`. Gaussian Naive Bayes, KNN, and SVM use model-specific subfolders. Generated files may contain participant and contact identifiers, annotations, and clinical outcomes. Keep them local and clear notebook outputs before committing notebooks after a run.

The aggregate comparison is transcribed from the archived CSC 667 final presentations. Slide 9 of v3 gives ROC-AUC, balanced accuracy, sensitivity, specificity, and precision. Slide 17 of v1 agrees on those values and also reports average precision and accuracy. The CSV uses the slide values as reported, including their rounding. Columns ending in `_pct` are percentages. ROC-AUC and average precision use a 0–1 scale. [Archived model comparison](results/model_comparison.csv)

| Model | Pooled ROC-AUC | Average precision |
|---|---:|---:|
| Gradient Boosting | 0.775 | 0.378 |
| Random Forest | 0.774 | 0.383 |
| AdaBoost | 0.770 | 0.372 |
| Extra Trees | 0.752 | 0.366 |
| Logistic Regression | 0.748 | 0.370 |
| K-Nearest Neighbors | 0.748 | 0.379 |
| LDA | 0.744 | 0.341 |
| Gaussian Naive Bayes | 0.736 | 0.367 |
| Decision Tree | 0.732 | 0.317 |
| SVM | 0.724 | 0.338 |

The ROC-AUC chance reference is 0.50. The average-precision baseline is approximately 0.108, the SOZ prevalence. Always predicting non-SOZ would yield about 89.2% accuracy and zero SOZ recall.

## Research limitations and reproduction status

- The evaluation covers one source dataset and 35 eligible patients. Performance on an external site or another population remains untested here.
- The prediction target is the dataset's SOZ annotation transferred to bipolar pairs. Electrode placement limits anatomical coverage and adjacent-pair labels cannot resolve which individual contact initiated a seizure.
- The workflow depends on annotated onset, post-onset signal, and across-channel normalization within the seizure being scored. It evaluates retrospective SOZ classification under those inputs. Clinical usefulness and real-time seizure detection require separate validation.
- The optional permutation analysis uses fixed settings informed by the original folds. It does not rerun the full tuning and threshold-selection procedure for every shuffle.
- Dependency installation, `pip check`, notebook syntax and imports, path configuration, and synthetic-input smoke tests for bipolar feature extraction and all ten model pipelines passed on Windows with Python 3.11.9.
- The comparison reflects archived results. The original data and full historical dependency lock are unavailable in the project archive. Full model reproduction with the original EDF recordings has not been verified for this publication copy.
- A software license is pending project-owner approval.
