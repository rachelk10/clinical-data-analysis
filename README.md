# Clinical Data Analysis — Healthcare ML Project

End-to-end machine learning pipeline on synthetic patient data, demonstrating statistical analysis, hypothesis testing, NLP on clinical text, and predictive modeling for hospital readmission.

---

## Project Structure

```
cinic/
├── main.py                     # Pipeline entry point
├── requirements.txt
├── src/
│   ├── data/
│   │   ├── generate.py         # Synthetic patient dataset (800 patients, lab values, clinical notes)
│   │   └── loader.py           # Preprocessing, encoding, train/test split
│   ├── stats/
│   │   └── analysis.py         # Descriptive stats, t-test, chi-square, correlation matrix
│   ├── nlp/
│   │   └── text_processor.py   # Text cleaning, TF-IDF vectorization, embeddings
│   ├── features/
│   │   └── engineering.py      # Abnormal lab flags, normalization, combined feature matrix
│   └── models/
│       └── classifier.py       # Logistic Regression, Random Forest, cross-validation, ROC-AUC
└── tests/
    ├── test_data.py
    ├── test_stats.py
    └── test_nlp.py
```

---

## Dataset

Synthetic dataset of **800 patients** with the following features:

| Column | Description |
|---|---|
| `age` | Patient age (18–95) |
| `gender` | M / F |
| `bmi` | Body mass index |
| `glucose` | Fasting blood glucose (mg/dL) |
| `creatinine` | Serum creatinine (mg/dL) |
| `hemoglobin` | Hemoglobin level (g/dL) |
| `wbc` | White blood cell count (10³/µL) |
| `diagnosis_category` | pneumonia / diabetes / cardiac / renal / other |
| `admission_notes` | Short clinical text note per patient |
| `readmitted` | Binary target: 1 = readmitted within 30 days |

Lab values are generated with realistic distributions and mild shifts per diagnosis category, making the classification task learnable.

---

## Pipeline Overview

### 1. Statistical Analysis (`src/stats/analysis.py`)
- Descriptive statistics (mean / std / median) grouped by readmission status
- Independent-samples **t-test** for each lab value vs. readmission
- **Chi-square test** for categorical variables (gender, diagnosis category)
- **Pearson correlation matrix** across all lab values

Key findings on synthetic data:
- `age` (p=0.011) and `creatinine` (p=0.0002) are significantly associated with readmission
- `diagnosis_category` is strongly associated with readmission (chi² p=0.0004)

### 2. NLP Pipeline (`src/nlp/text_processor.py`)
- Text cleaning: lowercase, remove digits and punctuation, filter clinical stopwords
- **TF-IDF vectorization** (100 features, sublinear TF scaling)
- Top-term analysis per readmission group to surface discriminative clinical language
- **Sentence embeddings** via `sentence-transformers` (`all-MiniLM-L6-v2`), with automatic fallback to TF-IDF if the library is not installed

### 3. Feature Engineering (`src/features/engineering.py`)
- Binary flags for abnormal lab values (outside clinical reference ranges)
- **StandardScaler** normalization of continuous features
- Combined structured + NLP feature matrix (112 features total)

### 4. Classification Models (`src/models/classifier.py`)

| Model | Test Accuracy | ROC-AUC | CV ROC-AUC (5-fold) |
|---|---|---|---|
| Logistic Regression | 0.55 | 0.56 | 0.58 ± 0.015 |
| Random Forest | 0.49 | 0.51 | 0.56 ± 0.015 |

> Note: Moderate AUC is expected on synthetic data — the signal is intentionally subtle to reflect realistic clinical noise.

---

## Setup

```bash
# 1. Clone / navigate to project
cd cinic

# 2. (Recommended) Create a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Install sentence-transformers for richer embeddings
pip install sentence-transformers
```

---

## Usage

```bash
# Run the full pipeline
python main.py

# Run tests
pytest tests/ -v
```

---

## Technologies

- **Python 3.11+**
- `scikit-learn` — ML models, preprocessing, evaluation
- `pandas` / `numpy` — data manipulation
- `scipy` — statistical hypothesis testing
- `sentence-transformers` *(optional)* — contextual text embeddings
- `pytest` — unit testing

---

## Cloud Deployment

The pipeline is designed to run locally but is fully portable to cloud environments. Potential extensions:

- **Azure ML / AWS SageMaker** — wrap `main.py` as a training job
- **MLflow** — add experiment tracking (metrics, model registry)
- **Docker** — containerize with a `Dockerfile` for reproducible deployment

---

## Disclaimer

This project uses **synthetic data only**. No real patient information is used or required.
