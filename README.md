# Mental illness prediction from patient survey data

Group school project at DSTI. It uses the NYS Office of Mental Health 2019 Patient Characteristics Survey (196,102 rows, 76 columns) to predict mental illness.

## What it does
- Cleans and explores the data.
- Compares logistic regression, decision tree and random forest, with and without SMOTE.
- Serves predictions from the random forest in a Streamlit app.

## Run
```bash
git clone https://github.com/aarjunvarma/Machine-Learning-Group-Project.git
cd Machine-Learning-Group-Project
pip install -r requirements.txt
streamlit run "Web App/ML_app_code/webapp_file_copy.py"
```
The model file is stored with Git LFS. The notebook is `Note Books/ML_CODE_FINAL.ipynb`.

## Known limitation
The model inputs include diagnosis columns (for example Serious Mental Illness) that largely give away the target. The scores therefore overstate how well mental illness can be predicted. Next step: remove those columns, retrain and report the new scores.

## Authors
Arjun Chintham, Lyna Mouhoubi, Nirusa Jegaseelan, Amina Rabehi
