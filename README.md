# Mental illness prediction from patient survey data

Group school project at DSTI. It uses the NYS Office of Mental Health 2019 Patient Characteristics Survey (196,102 rows, 76 columns) to predict mental illness.

## What it does
- Cleans and explores the data.
- Compares logistic regression, decision tree and random forest, with and without SMOTE.
- Serves predictions from a random forest in a Streamlit app.

## Follow-up: retrained without diagnosis columns

The school version used diagnosis columns as inputs, and also used them to correct and fill the label. When `Serious Mental Illness` is `YES`, `Mental Illness` is `YES` in every such row, so the scores overstated the model.

`Scripts/train_without_diagnosis.py` takes the survey's own answer as the label, drops the 1,985 rows answering `UNKNOWN`, and removes `Serious Mental Illness`, `Principal Diagnosis Class` and `Additional Diagnosis Class`. Only 2.9% of the remaining rows answer `NO`, so the scores below treat `NO` as the class to find.

Test set of 38,824 rows. Model and threshold were chosen on a separate validation set. The "with diagnosis columns" row is a rerun on this split with the raw label, not the score published by the school project.

| Inputs | ROC-AUC | Balanced accuracy | Precision (`NO`) | Recall (`NO`) | Accuracy |
|---|---:|---:|---:|---:|---:|
| Always answer `YES` | 0.500 | 0.500 | 0.000 | 0.000 | 0.971 |
| With diagnosis columns (logistic regression) | 0.987 | 0.977 | 0.397 | 0.998 | 0.956 |
| **Without diagnosis columns (random forest)** | **0.851** | **0.766** | **0.078** | **0.821** | **0.715** |
| Also without substance, developmental and dementia columns (random forest) | 0.847 | 0.761 | 0.080 | 0.793 | 0.731 |

What this means:
- The honest model finds 82% of the `NO` rows, but only 8 in 100 of its `NO` predictions are right. It is weak.
- Plain accuracy is misleading here: always answering `YES` scores 0.971.
- Everyone in the survey already uses public mental health services. The model says nothing about the general population and is not a medical tool.

The notebook and report are the original school work and still show the earlier scores.

## Run
```bash
git clone https://github.com/aarjunvarma/Machine-Learning-Group-Project.git
cd Machine-Learning-Group-Project
pip install -r requirements.txt
streamlit run "Web App/ML_app_code/webapp_file_copy.py"
```
Data and models are stored with Git LFS. The notebook is `Note Books/ML_CODE_FINAL.ipynb`.

Retrain and test:
```bash
python Scripts/train_without_diagnosis.py
python -m unittest discover -s tests
```

## Authors
Arjun Chintham, Lyna Mouhoubi, Nirusa Jegaseelan, Amina Rabehi
