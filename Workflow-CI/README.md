# Workflow-CI — Heart Disease MLOps

Repository ini berisi workflow CI/CD untuk re-training model Heart Disease UCI secara otomatis menggunakan **MLflow Project** dan **GitHub Actions**.

## Struktur Repository

```
Workflow-CI/
├── .github/
│   └── workflows/
│       └── ci.yml                          ← GitHub Actions workflow
└── MLProject/
    ├── MLProject                           ← konfigurasi MLflow Project
    ├── conda.yaml                          ← environment dependencies
    ├── modelling.py                        ← script training
    ├── heart_disease_preprocessing_train.csv
    └── heart_disease_preprocessing_test.csv
```

## Cara Kerja

Workflow CI otomatis berjalan ketika:
- Ada **push ke branch `main`**
- Dipantik secara manual via **workflow_dispatch**

### Tahapan CI:
1. Checkout repository
2. Setup Python 3.12.7
3. Install dependencies (mlflow, scikit-learn, dll)
4. Prepare dataset
5. Jalankan `mlflow run MLProject/`
6. Upload artefak MLflow ke GitHub Actions artifacts

## Menjalankan Secara Lokal

```bash
# Install dependencies
pip install mlflow==2.19.0 scikit-learn pandas numpy

# Jalankan MLflow Project
mlflow run MLProject/ --env-manager local
```

## Author
Andi Rafli — Proyek Akhir Membangun Sistem Machine Learning (Dicoding)
