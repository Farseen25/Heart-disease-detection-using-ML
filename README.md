# Heart-disease-detection-using-ML
Heart disease prediction using machine learning: compares multiple classifiers on patient health data, with a Streamlit web interface.

# Heart Disease Prediction

A machine learning project that predicts heart disease from patient health data, with a Streamlit web interface.

## Models compared
| Model | Accuracy |
|---|---|
| KNN | 88.6% |
| Logistic Regression | 87.5% |
| Naive Bayes | 87.0% |
| SVM | 86.4% |
| Decision Tree | 75.0% |

## Run it
```
pip install -r requirements.txt
streamlit run app.py --theme.base dark
```

## Known issue
Scaling is applied incorrectly before saving the model files, so the app's predictions are not yet reliable. There is also some data leakage that may affect the scores.

**For learning purposes only. Not medical advice.**
