# Purchase Intention Prediction (ML)

Predicts whether an e-commerce visitor will make a purchase from their session data, and explains each prediction. Course project for *Fundamentals of Machine Learning*. The code, results and web interface are in Turkish.

![Web interface](docs/interface.png)

## Data

UCI [Online Shoppers Purchasing Intention](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) dataset: 12,330 sessions, 17 features, target `Revenue` (about 15% positive). Licensed CC BY 4.0, included as `data/online_shoppers_intention.csv`.

## What was done

- **Models:** 5 classifiers (logistic regression, k-NN, SVM, decision tree, MLP neural network) and 2 ensembles (random forest for bagging, LightGBM for boosting).
- **Evaluation:** hold-out split and stratified 10-fold cross-validation, with accuracy, sensitivity, specificity, precision, F1 and AUC.
- **Plots and tests:**
  - confusion matrices, ROC curves and MLP training curves;
  - pairwise McNemar tests between models;
  - a feature ablation study.
- **Explanations:** SHAP values for the best model.
- **Feature selection:** mutual information ranking, with the number of features chosen by inner 5-fold CV and the one-standard-error rule. This kept 8 of the 17 features, and every experiment was repeated on that subset.
- **Web app:** Flask with HTML, CSS and JavaScript.
  - Shows `predict()` and `predict_proba()` and a SHAP explanation for each prediction.
  - Writes an AI report about the prediction, which can be downloaded as a PDF.

## Results (10-fold CV, selected 8 features)

| Model | Accuracy | Sensitivity | Specificity | F1 | AUC |
|---|---|---|---|---|---|
| Logistic regression | 0.870 | 0.803 | 0.882 | 0.659 | 0.919 |
| k-NN | 0.834 | 0.841 | 0.833 | 0.613 | 0.904 |
| SVM | 0.852 | 0.858 | 0.850 | 0.644 | 0.920 |
| Decision tree | 0.855 | 0.817 | 0.862 | 0.638 | 0.910 |
| MLP | 0.857 | 0.856 | 0.857 | 0.652 | 0.933 |
| **Random forest** | **0.891** | 0.744 | **0.918** | **0.681** | 0.931 |
| LightGBM | 0.877 | 0.802 | 0.891 | 0.672 | 0.931 |

Random forest has the best accuracy and F1 and is the model used in the web app. With 8 features it performs about the same as with all 17 (full set: accuracy 0.895, F1 0.682). `PageValues` is by far the most informative feature. All tables and figures are in `deneyler/sonuclar/`: `tam` holds the results for all features and `secili` the results for the selected ones.

## Running

```powershell
pip install -r requirements.txt
cd backend
python egit_son_model.py --senaryo secili   # trains and saves the final model
python app.py                                # http://127.0.0.1:5000
```

The AI report uses an OpenAI-compatible NVIDIA NIM endpoint. The key is read from the `NVIDIA_API_KEY` environment variable. Without a key, or without network access, a rule-based report is produced instead.

To reproduce the experiments:

```powershell
cd deneyler
python deney.py --senaryo tam
python oznitelik_secimi.py
python deney.py --senaryo secili
```

## Layout

```
backend/    cekirdek.py (preprocessing, models), egit_son_model.py, app.py (Flask API)
frontend/   HTML template, CSS, JavaScript
deneyler/   experiment scripts and all results (CSV, JSON, PNG)
data/       dataset
```

The trained model file is not committed (about 75 MB). `egit_son_model.py` recreates it in a few seconds.

## License

Code: MIT. Dataset: CC BY 4.0 (Sakar, C.O., Polat, S.O., Katircioglu, M. & Kastro, Y., UCI Machine Learning Repository).
