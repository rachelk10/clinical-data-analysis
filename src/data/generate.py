"""
Synthetic patient dataset generator.

Produces a realistic-looking medical DataFrame with:
- Demographics: age, gender, BMI
- Lab values: glucose, creatinine, hemoglobin, WBC
- Clinical text: admission_notes (short template sentences per diagnosis)
- Target label: readmitted (binary, 0/1)
"""

import numpy as np
import pandas as pd


# Clinical note templates per diagnosis category
_NOTE_TEMPLATES: dict[str, list[str]] = {
    "pneumonia": [
        "Patient presents with productive cough, fever, and decreased breath sounds.",
        "Chest X-ray shows bilateral infiltrates consistent with pneumonia.",
        "Patient reports dyspnea and pleuritic chest pain for three days.",
        "Elevated WBC with neutrophilia, oxygen saturation 92% on room air.",
        "History of recurrent respiratory infections, currently febrile.",
    ],
    "diabetes": [
        "Patient admitted with poorly controlled blood glucose and polyuria.",
        "HbA1c elevated, patient reports increased thirst and blurred vision.",
        "Diabetic patient presenting with hyperglycemia and fatigue.",
        "Glucose levels critical, adjusting insulin regimen accordingly.",
        "Patient with type 2 diabetes, foot ulcer noted on physical exam.",
    ],
    "cardiac": [
        "Patient presents with chest pain radiating to left arm and diaphoresis.",
        "ECG changes noted, troponin levels elevated on serial testing.",
        "History of hypertension and hyperlipidemia, admitted for chest tightness.",
        "Patient reports palpitations and exertional dyspnea since yesterday.",
        "New onset atrial fibrillation with rapid ventricular response.",
    ],
    "renal": [
        "Patient admitted with elevated creatinine and decreased urine output.",
        "Acute kidney injury suspected, IV fluids and nephrology consult ordered.",
        "Chronic kidney disease stage 3, presenting with peripheral edema.",
        "Urinalysis shows proteinuria and hematuria, renal biopsy planned.",
        "Patient on dialysis presenting with volume overload and shortness of breath.",
    ],
    "other": [
        "Patient admitted for observation following fall with contusion.",
        "Elective procedure scheduled, pre-operative labs within normal limits.",
        "Patient presents with generalized weakness and dehydration.",
        "Routine admission for IV antibiotic therapy, tolerating well.",
        "Patient with history of anemia presenting for transfusion support.",
    ],
}


def generate_patient_data(n: int = 800, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic patient DataFrame.

    Args:
        n: Number of patients to generate.
        seed: Random seed for reproducibility.

    Returns:
        DataFrame with columns: patient_id, age, gender, bmi, glucose,
        creatinine, hemoglobin, wbc, diagnosis_category, admission_notes,
        readmitted.
    """
    rng = np.random.default_rng(seed)
    categories = ["pneumonia", "diabetes", "cardiac", "renal", "other"]
    weights = [0.22, 0.28, 0.20, 0.15, 0.15]  # realistic proportions

    diagnosis_category = rng.choice(categories, size=n, p=weights)

    # Demographics
    age = rng.normal(loc=58, scale=16, size=n).clip(18, 95).astype(int)
    gender = rng.choice(["M", "F"], size=n, p=[0.52, 0.48])
    bmi = rng.normal(loc=27.5, scale=5.5, size=n).clip(15, 55).round(1)

    # Lab values — mild shift per diagnosis to make model learnable
    glucose_base = np.where(diagnosis_category == "diabetes", 180, 100)
    glucose = (glucose_base + rng.normal(0, 30, n)).clip(60, 400).round(1)

    creatinine_base = np.where(diagnosis_category == "renal", 2.8, 1.0)
    creatinine = (creatinine_base + rng.normal(0, 0.4, n)).clip(0.4, 10.0).round(2)

    hemoglobin_base = np.where(gender == "M", 14.5, 13.0)
    hemoglobin = (hemoglobin_base + rng.normal(0, 1.5, n)).clip(7.0, 18.0).round(1)

    wbc_base = np.where(diagnosis_category == "pneumonia", 13.5, 7.5)
    wbc = (wbc_base + rng.normal(0, 2.0, n)).clip(2.0, 30.0).round(1)

    # Clinical text — one note per patient
    admission_notes = [
        rng.choice(_NOTE_TEMPLATES[cat]) for cat in diagnosis_category
    ]

    # Target label — readmission risk driven by lab abnormalities + age
    readmit_score = (
        0.015 * (age - 50)
        + 0.002 * (glucose - 100)
        + 0.15 * (creatinine - 1.0)
        + 0.05 * (wbc - 7.5)
        - 0.03 * (hemoglobin - 13.0)
        + rng.normal(0, 0.5, n)
    )
    readmit_prob = 1 / (1 + np.exp(-readmit_score))
    readmitted = (rng.random(n) < readmit_prob).astype(int)

    df = pd.DataFrame(
        {
            "patient_id": [f"P{str(i).zfill(4)}" for i in range(1, n + 1)],
            "age": age,
            "gender": gender,
            "bmi": bmi,
            "glucose": glucose,
            "creatinine": creatinine,
            "hemoglobin": hemoglobin,
            "wbc": wbc,
            "diagnosis_category": diagnosis_category,
            "admission_notes": admission_notes,
            "readmitted": readmitted,
        }
    )

    return df
