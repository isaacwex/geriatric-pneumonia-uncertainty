# Uncertainty-aware weakly supervised CNNs for pneumonia detection in geriatric chest X-rays

Code for the manuscript *"Uncertainty-Aware Weakly Supervised Deep Learning for Pneumonia Detection from Geriatric Chest X-Rays: A Comparative Study of DenseNet, ResNet, and VGG"* (Frontiers in Big Data, manuscript 2006629).

The repository contains the code that produced the reported results. The images are not redistributed (see **Data**).

## Contents

| Path | What it does |
|---|---|
| `config/label_mapping.csv` | Mapping of ChestX-ray8 and CheXpert findings to the six label groups, the binary pneumonia target `y` and the three-level weak target `u` (0 definite negative, 1 pneumonia, 2 pneumonia-mimicking airspace opacity). Pneumonia takes priority over all other findings; for CheXpert the order after pneumonia is Cardiomegaly, Pleural/Extrapulmonary/Volume Disease, No Finding, Uncertain. |
| `notebooks/01_training_with_auxiliary_head.ipynb` | Data loading, patient-level 60/20/20 split, model definitions (DenseNet121, ResNet50, VGG19-BN with the primary and auxiliary heads), training configuration, evaluation, Grad-CAM and the IoU analysis. |
| `notebooks/02_training_without_auxiliary_head_ablation.ipynb` | The first-submission models without the auxiliary head (kept for the record; superseded by notebook 04/04b, see the Methods). |
| `notebooks/03_evaluation_and_paired_tests.ipynb` | Local test-set inference from saved checkpoints (final or best-validation weights), metrics at the F1-optimal threshold, paired DeLong and McNemar tests, patient-level bootstrap confidence intervals, and the comparison of final and best-validation checkpoints. |
| `notebooks/04_matched_retraining_without_auxiliary_head.ipynb` | Matched retraining of the models without the auxiliary head: same model class, data, loop and hyperparameters as the models with the head, with the auxiliary loss switched off (α = 0). Local (CPU/GPU) version. |
| `notebooks/04b_matched_retraining_kaggle.ipynb` | The same matched retraining as run for the paper on a Kaggle T4 GPU (micro-batches of 128 for DenseNet121 and ResNet50, per-epoch checkpoint backup to a private Kaggle dataset). |
| `notebooks/04c_matched_retraining_with_head_kaggle.ipynb` | The same retraining on the same hardware with the auxiliary loss switched on (α = 0.5), for a fully matched comparison and for further seeds. Not part of the reported results. |
| `scripts/per_dataset_checks.py` | Per-dataset (CheXpert, ChestX-ray8) ROC-AUC, prevalence, DeLong and McNemar tests from the saved test predictions (output: `results/per_dataset_checks.txt`; Supplementary Table S3). |
| `scripts/prepare_kaggle_data.py` | Makes the 256-pixel lossless copy of the image folders used for the Kaggle retraining and checks that it is identical after the training transform. |
| `scripts/paired_tests.py` | Stand-alone DeLong (fast Sun–Xu implementation), McNemar and threshold functions. |
| `scripts/recount_cohort.py` | Recounts images, patients, sex and projection from the exported file names, and checks that no patient appears in more than one split. |
| `scripts/chexpert_overwrite_check.py` | Rebuilds the CheXpert export from the CheXpert label files and quantifies the effect of file-name collisions (cohort composition before and after, patient coverage, label agreement). |
| `figures/figure1.py` | Draws Figure 1. |
| `figures/training_curves_no_head.py` | Draws Figures 5–7 from `results/training_histories/`. |
| `results/` | Summary results reported in the paper and Supplementary Table S2: metrics, paired with/without-head tests, architecture DeLong tests, final versus best-validation weights, and the training histories of the retrained models without the head. Per-image predictions are not shared because they are keyed to dataset file names. |

## Training configuration (as used)

AdamW (weight decay 1e-4); learning rate 2e-4 for DenseNet121 and ResNet50, 1e-4 for VGG19; gradient accumulation over 4 steps; batch size 256 / 256 / 128; ReduceLROnPlateau (factor 0.5, patience 3); early stopping on validation loss (patience 7, min_delta 0.0005); gradient clipping 1.0; mixed precision; positive-class weight = negatives / positives; α = 0.5 for the auxiliary loss; random seed 42. The notebooks were run on a cloud GPU with the data in a Google Cloud Storage bucket; set `YOUR_GCS_BUCKET` and `YOUR_GCP_PROJECT_ID`, or point the path settings to a local copy of the data.

## Results files

`*_final_weights.csv` use the weights at the end of training (main text, Tables 1 and 3); `*_best_weights.csv` use the weights with the lowest validation loss (Supplementary Table S2). ΔROC-AUC is with − without the head; confidence intervals come from 2,000 patient-level bootstrap resamples. Threshold-dependent metrics are at the F1-optimal threshold on the test set. For VGG19 with the head two thresholds give almost the same F1-score (0.5456 and 0.5457); Table 1 reports the original operating point, so its recall and specificity differ from `metrics_final_weights.csv`.

## Data

* CheXpert v1.0 (Stanford AIMI): https://stanfordaimi.azurewebsites.net/ (research use agreement required)
* NIH ChestX-ray8 / ChestX-ray14: https://nihcc.app.box.com/v/ChestXray-NIHCC

Inclusion: frontal images of patients aged 65 years or older with at least one finding in `config/label_mapping.csv`. Labels: VisualCheXbert image-level labels for CheXpert and the NIH `Data_Entry_2017_v2020.csv` labels for ChestX-ray8. The CheXpert Lung Lesion label is not mapped, and the evaluation notebook skips files of that group.

## Reproducing the evaluation

```
pip install -r requirements.txt
jupyter notebook notebooks/03_evaluation_and_paired_tests.ipynb   # edit the paths in section 1
python scripts/chexpert_overwrite_check.py --csv <CheXpert>/train.csv <CheXpert>/valid.csv --export <dataset root> --out chexpert_check
```
Trained model weights: https://doi.org/10.5281/zenodo.25492098

## Licence

MIT (see `LICENSE`). The datasets keep their own licences.

## Citation

Please cite the article once published.
