# Employee Attrition Prediction

Predicting whether an employee will leave the company (`Attrition` = Left / Stayed) from
59,598 employee records: EDA, statistical tests, feature engineering, **12 machine-learning
models and 3 deep-learning (MLP) models**.

> 🇮🇷 خلاصه‌ی فارسی در [انتهای همین فایل](#فارسی) آمده است.

## Results

Stratified 80 / 20 split (47,678 / 11,920). Models compared by **3-fold cross-validated ROC-AUC**
on the training set, then evaluated once on the test set. Classes are nearly balanced
(47.6 % left), so accuracy is meaningful too.

| model | CV ROC-AUC | test accuracy | test F1 | test ROC-AUC |
|---|---|---|---|---|
| **CatBoost** (selected) | **0.849 ± 0.003** | 0.756 | 0.744 | 0.850 |
| Gradient Boosting | 0.849 | 0.756 | 0.743 | 0.850 |
| XGBoost | 0.848 | 0.755 | 0.742 | 0.850 |
| Logistic Regression | 0.841 | 0.748 | 0.733 | 0.842 |
| DL Model 3 (Regularized MLP) | – | 0.749 | 0.734 | 0.843 |
| KNN (weakest) | 0.783 | 0.710 | 0.706 | 0.789 |

All 15 models: [results/model_comparison.csv](results/model_comparison.csv). The boosting
models are within the cross-validation noise of each other, so the ranking between them is
not meaningful.

![Attrition rate by group](docs/figures/attrition_rates.png)

### What drives attrition in this data

| factor | attrition rate |
|---|---|
| Job level: Entry / Mid / Senior | 63 % / 46 % / 20 % |
| Marital status: Single / Divorced / Married | 67 % / 41 % / 36 % |
| Remote work: No / Yes | 53 % / 25 % |
| Work-life balance: Poor / Fair / Good / Excellent | 60 % / 57 % / 41 % / 36 % |
| Gender: Female / Male | 53 % / 43 % |

Longer commutes and fewer promotions also go with more attrition. With Bonferroni correction,
Employee Recognition, Job Role, Leadership Opportunities and Monthly Income are **not**
significantly related to attrition.

### Data-quality note

About **24 % of rows imply the employee joined the company before age 14**
(`Age − Years at Company < 14`). Some patterns are also unusual: "Very High" job satisfaction
has more attrition than "High", and income depends strongly on job role but not on job level
or education. The dataset is very likely synthetic, so the findings are good for practising
analysis but not for real HR decisions.

## Changes compared with the first version of this project

- **Statistical tests fixed.** All t-tests returned `nan` because the target was still text
  (`Stayed` / `Left`) when the groups were filtered with `== 0` / `== 1`. They are now
  Mann-Whitney U and Chi-square tests with Bonferroni correction.
- **No test-set leakage in deep learning.** The MLPs used the test set as validation data.
  Validation now comes from the training data (15 %), with EarlyStopping and checkpoints on
  validation AUC.
- **Model selection by cross-validated ROC-AUC** instead of a single test-set accuracy. The
  full list of 12 models is used, and a data-plausibility section is added.
- **Robust encoding.** Fixed category lists mean a single new employee encodes to the same
  columns as the training data (the old `get_dummies` approach breaks on small inputs). One-hot
  encoding is kept for the "ordered" categories, because attrition is not monotonic in them
  (tested: ordinal encoding lowered Logistic Regression from 0.841 to 0.829 ROC-AUC).
- Three engineered features: `Start Age`, `Years per Promotion`, `Company Share of Career`.

## Project contents

```
notebooks/employee_attrition_prediction.ipynb   full analysis (executed, with outputs)
src/attrition/
  data.py      load + validate the CSV, encode features (fixed category lists)
  predict.py   predict attrition probability for new employees with the saved model
results/model_comparison.csv
docs/figures/  attrition rates, ROC + confusion matrix, feature importance, model comparison, DL curves
tests/         pytest (uses a small generated CSV)
data/README.md where to get the dataset
```

## How to run

```bash
git clone https://github.com/AziziArya/employee-attrition-prediction.git
cd employee-attrition-prediction
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

1. Put the dataset at `data/employee_attrition.csv` (see [data/README.md](data/README.md)).
2. `jupyter notebook notebooks/employee_attrition_prediction.ipynb` → Run All
   (about 10 minutes on CPU). This saves `models/best_model.joblib` (CatBoost).
3. Predict for new employees (same columns as the dataset):

```bash
python -m attrition.predict --csv new_employees.csv
```

Tests: `pip install -r requirements-dev.txt`, then `pytest -q` (6 tests; no dataset needed).

## Limitations

- Likely synthetic data (see the data-quality note).
- SVM (RBF) was trained on a random 10,000-row sample of the training set, because the full set
  is too slow for a kernel SVM.
- Run on Linux CPU (Python 3.13, scikit-learn 1.9, TensorFlow 2.22); not tested on Windows.

## License

Code: see [LICENSE](LICENSE). The dataset is not included.

---

<a id="فارسی"></a>
## فارسی

**پیش‌بینی ترک شغل کارکنان.** روی داده‌ی ۵۹,۵۹۸ کارمند، EDA، آزمون‌های آماری، مهندسی
ویژگی، ۱۲ مدل یادگیری ماشین و ۳ مدل یادگیری عمیق اجرا شد.

- **نتیجه:** بهترین مدل **CatBoost** است، با دقت ۷۵.۶٪ و ROC-AUC برابر ۰.۸۵ روی داده‌ی تست.
  مدل‌های Boosting تقریباً هم‌سطح‌اند و Logistic Regression هم به ۰.۸۴ می‌رسد.
- **مهم‌ترین عوامل ترک شغل:** سطح شغلی پایین، مجرد بودن، دورکار نبودن و تعادل ضعیف کار و
  زندگی.
- **اصلاح‌ها نسبت به نسخه‌ی قبلی:**
  - آزمون‌های t که همه `nan` بودند درست شدند.
  - داده‌ی تست دیگر برای validation شبکه‌ی عصبی استفاده نمی‌شود.
  - انتخاب مدل با اعتبارسنجی متقاطع انجام می‌شود.
  - کدگذاری داده برای پیش‌بینی کارمند جدید درست شد.
- **نکته:** حدود ۲۴٪ ردیف‌ها نشان می‌دهند کارمند قبل از ۱۴ سالگی وارد شرکت شده است.
  یعنی داده احتمالاً ساختگی است و نتایج برای تمرین‌اند، نه تصمیم‌گیری واقعی.
