# IonNovo

**Deep Learning-based IonNovo Enables Physically Constrained De Novo Peptide Sequencing with Interpretable Confidence Scoring**

IonNovo is a physics-informed de novo peptide-sequencing framework designed for **reference-limited and dark proteomics**. It combines multiscale spectral feature extraction with auxiliary precursor-mass, charge-state, and collision-cross-section (CCS) prediction, and provides an interpretable peptide-level confidence score (**IonNovo-score**) together with post hoc calibration. A hard precursor-mass rule (20 ppm) is additionally enforced during beam-search decoding.

## Highlights

- **Accurate under limited data**: high masked amino-acid accuracy with a small-to-medium annotated training set, and a clear performance plateau as data size grows.
- **Hard + soft physical constraints**: a 20 ppm mass-constrained beam search during decoding, plus differentiable mass/charge/CCS auxiliary losses during training.
- **Interpretable confidence**: IonNovo-score fuses model confidence, precursor-mass agreement, fragment-ion support, and ion-mobility consistency, and is mapped to an expected sequence error.
- **Robust weighting**: a 14-scheme sensitivity analysis shows the multi-evidence score is stable across weight choices.

## Repository structure

```
.
├── train.py                 # Training script with ablation switches
├── metrics.py               # AA precision/recall and peptide recall evaluation
├── weight_sensitivity.py    # IonNovo-score weight sensitivity analysis
├── denovo/
│   ├── denovo.py            # Inference / decoding (mass-constrained beam, IonNovo-score)
│   ├── evaluation.py        # Prediction visualization
│   └── utils.py             # MGF parsing, preprocessing, utilities
├── example/
│   ├── test.mgf             # Example spectra
│   └── example.txt          # Example output
├── environment.yaml         # Conda environment
├── requirements.txt         # pip dependencies
└── README.md
```

## Installation

Option 1 — Conda:

```bash
conda env create -f environment.yaml
conda activate ionnovo
```

Option 2 — pip (Python 3.7 recommended):

```bash
pip install -r requirements.txt
```

## Usage

### 1. Training

Prepare the annotated spectra as `train.mgf` and `validation.mgf` in the working directory (the peptide sequence is read from the `SEQ` field), then run:

```bash
python train.py
```

Ablation settings (each model is trained from scratch under otherwise identical conditions):

```bash
python train.py --tcn 0              # remove the TCN backbone
python train.py --bottomup 0         # remove bottom-up feature fusion
python train.py --dynamic_weight 0   # remove dynamic auxiliary-weight scheduling
python train.py --ema_eval 0         # remove EMA at evaluation
python train.py --norm none          # remove normalization
python train.py --norm ln            # replace instance norm with layer norm
```

The best checkpoint is saved as `novo4.hdf5`.

### 2. De novo inference

`denovo.py` imports `utils` from the same folder, so run it inside the `denovo/` directory:

```bash
cd denovo
python denovo.py --input ../example/test.mgf --output result.tsv --model model.h5 --mass_beam
```

Key options:

- `--mass_beam`: enable beam search with the precursor-mass constraint.
- `--beam_ppm`: mass tolerance in ppm (default 20).
- `--beam_size`, `--beam_topk`: beam width and per-position expansion.
- `--title_rescue`: rescue low-confidence predictions using the peptide text in `TITLE`.
- `--eval_title`: report the exact-match rate when `TITLE` holds the ground-truth peptide.

### 3. Evaluation

```bash
python metrics.py --input denovo/result.tsv
```

This reports amino-acid precision, amino-acid recall, and peptide recall under a unified matching protocol (I/L normalized).

### 4. Weight sensitivity

```bash
python weight_sensitivity.py --input denovo/result.tsv
```

This recomputes the IonNovo-score under the default and 14 alternative weight schemes and outputs the calibration RMSE and Spearman/Pearson correlations.

## Example data

The `example/` folder contains a small MGF file (`test.mgf`) and a corresponding example output (`example.txt`) so that the inference and scoring workflow can be tested without a full training run.

## Citation

If you use IonNovo, please cite the accompanying manuscript (details to be updated upon publication):

> Huang, C.; et al. *Deep Learning-based IonNovo Enables Physically Constrained De Novo Peptide Sequencing with Interpretable Confidence Scoring.* Manuscript under revision.

## License

This project is released under the MIT License. See the LICENSE file for details.

## Contact

For questions or issues, please open an issue on GitHub or contact the corresponding author.
