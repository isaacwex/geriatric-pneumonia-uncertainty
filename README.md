# Uncertainty-aware weakly supervised CNNs for pneumonia detection in geriatric chest X-rays

Code for the manuscript *"Uncertainty-Aware Weakly Supervised Deep Learning for Pneumonia Detection from Geriatric Chest X-Rays: A Comparative Study of DenseNet, ResNet, and VGG"* (Frontiers in Big Data, manuscript 2006629).

The repository contains the code that produced the reported results. The images are not redistributed (see **Data**).

## Contents

| Path | What it does |
|---|---|
| `config/label_mapping.csv` | Mapping of ChestX-ray8 and CheXpert findings to the six label groups, the binary pneumonia target `y` and the three-level weak target `u` (0 definite negative, 1 pneumonia, 2 pneumonia-mimicking airspace opacity). Pneumonia takes priority over all other findings; for CheXpert the order after pneumonia is Cardiomegaly, Pleural/Extrapulmonary/Volume Disease, No Finding, Uncertain. |
| `notebooks/01_training_with_auxiliary_head.ipynb` | Data loading, patient-level 60/20/20 split, model definitions (DenseNet121, ResNet50, VGG19-BN with the primary and auxiliary heads), training configuration, evaluation, Grad-CAM and the IoU analysis. The models trained here (RTX A6000) are the *initial run*, used in the paper only for the comparison between training runs (Supplementary Table S4) and for Grad-CAM. |
| `notebooks/02_training_without_auxiliary_head_ablation.ipynb` | The first-submission models without the auxiliary head (kept for the record; superseded by notebook 04/04b, see the Methods). |
| `notebooks/03_evaluation_and_paired_tests.ipynb` | Local test-set inference from saved checkpoints (final or best-validation weights), metrics at the F1-optimal threshold, paired DeLong and McNemar tests, patient-level bootstrap confidence intervals, and the comparison of final and best-validation checkpoints. |
| `notebooks/04_matched_retraining_without_auxiliary_head.ipynb` | Matched retraining of the models without the auxiliary head: same model class, data, loop and hyperparameters as the models with the head, with the auxiliary loss switched off (α = 0). Local (CPU/GPU) version. |
| `notebooks/04b_matched_retraining_kaggle.ipynb` | The same matched retraining as run for the paper on a Kaggle T4 GPU (micro-batches of 128 for DenseNet121, per-epoch checkpoint backup to a private Kaggle dataset). |
| `notebooks/04c_matched_retraining_with_head_kaggle.ipynb` | The same training on the same hardware with the auxiliary loss switched on (α = 0.5). Together with 04b it gives the six matched models of the main results. |
| `notebooks/05_test_matched_models_kaggle.ipynb` | Test-set evaluation of the matched models with the head on Kaggle; writes the test predictions. |
| `scripts/matched_comparison.py` | All statistics of the main text and Supplementary Tables S2–S4 from the saved test predictions: metrics, with/without-head comparison, architecture tests, AP/PA views, within-dataset ROC-AUC, and matched versus initial run. |
| `scripts/per_dataset_checks.py` | Earlier per-dataset check with the models of the initial run (output: `results/per_dataset_checks.txt`; superseded by `results/within_dataset.csv`). |
| `scripts/prepare_kaggle_data.py` | Makes the 256-pixel lossless copy of the image folders used for the Kaggle retraining and checks that it is identical after the training transform. |
| `scripts/paired_tests.py` | Stand-alone DeLong (fast Sun–Xu implementation), McNemar and threshold functions. |
| `scripts/recount_cohort.py` | Recounts images, patients, sex and projection from the exported file names, and checks that no patient appears in more than one split. |
| `scripts/chexpert_overwrite_check.py` | Rebuilds the CheXpert export from the CheXpert label files and quantifies the effect of file-name collisions (cohort composition before and after, patient coverage, label agreement). |
| `scripts/collision_reweighting.py` | Test-set ROC-AUC after re-weighting the CheXpert test images to the composition before the file-name collisions (Supplementary Table S1, panel E; output: `results/collision_reweighting.csv`). |
| `figures/figure1.py` | Draws Figure 1. |
| `figures/training_curves_no_head.py` | Draws Figures 5–7 from `results/training_histories/`. |
| `figures/results_figures.py` | Draws Figures 2–4, 8, 10 and 11 for the matched models with the head. |
| `results/` | Summary results reported in the paper (see **Results files**) and the training histories of the six matched models. Per-image predictions are not shared because they are keyed to dataset file names. |

## Training configuration (as used)

AdamW (weight decay 1e-4); learning rate 2e-4 for DenseNet121 and ResNet50, 1e-4 for VGG19; gradient accumulation over 4 steps; batch size 256 / 256 / 128; ReduceLROnPlateau (factor 0.5, patience 3); early stopping on validation loss (patience 7, min_delta 0.0005); gradient clipping 1.0; mixed precision; positive-class weight = negatives / positives; α = 0.5 for the auxiliary loss; random seed 42. The six matched models (notebooks 04b and 04c) were trained on a Kaggle T4 GPU, where each DenseNet121 batch was processed as two micro-batches of 128. Notebooks 01 and 02 were run on a cloud GPU with the data in a Google Cloud Storage bucket; set `YOUR_GCS_BUCKET` and `YOUR_GCP_PROJECT_ID`, or point the path settings to a local copy of the data.

## Results files

`*_final_weights.csv` use the weights at the end of training (main text); `*_best_weights.csv` use the weights with the lowest validation loss (Supplementary Table S2). All come from the matched T4 models unless the name says otherwise. Differences are first − second (with − without the head; matched − initial run); confidence intervals come from 2,000 patient-level bootstrap resamples. Threshold-dependent metrics are at the F1-optimal threshold on the test set.

* `metrics_*`, `with_vs_without_head_*`, `architecture_tests_*`, `best_vs_final_weights.csv`, `ap_pa_final_weights.csv`: Tables 1–3, Results text and Supplementary Table S2
* `collision_reweighting.csv`: Supplementary Table S1, panel E
* `within_dataset.csv`: Supplementary Table S3
* `matched_vs_initial_run_*` and `initial_run/`: Supplementary Table S4

## Data

* CheXpert v1.0 (Stanford AIMI): https://stanfordaimi.azurewebsites.net/ (research use agreement required)
* NIH ChestX-ray8 / ChestX-ray14: https://nihcc.app.box.com/v/ChestXray-NIHCC

Inclusion: frontal images of patients aged 65 years or older with at least one finding in `config/label_mapping.csv`. Labels: VisualCheXbert image-level labels for CheXpert and the NIH `Data_Entry_2017_v2020.csv` labels for ChestX-ray8. The CheXpert Lung Lesion label is not mapped, and the evaluation notebook skips files of that group.

## Reproducing the evaluation

```
pip install -r requirements.txt
jupyter notebook notebooks/03_evaluation_and_paired_tests.ipynb   # edit the paths in section 1; writes the predictions
python scripts/matched_comparison.py --matched <predictions of notebook 05> --earlier <predictions of notebook 03> --out results
python scripts/chexpert_overwrite_check.py --csv <CheXpert>/train.csv <CheXpert>/valid.csv --export <dataset root> --out chexpert_check
```
Trained model weights (18 files: matched models with and without the head, and the initial run): https://doi.org/10.5281/zenodo.25594236 (version 1.1; the new models with the head have names ending in `_T4`)

## Licence

MIT (see `LICENSE`). The datasets keep their own licences.

## Citation

Please cite the article once published.
