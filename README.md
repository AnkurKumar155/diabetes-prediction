# Diabetes Prediction with Streamlit

A classroom demo based on the notebook's eight inputs, linear SVM, and 80/20
stratified split with random state 2. The app trains on the bundled
[public Pima Indians Diabetes CSV](https://github.com/anshulsavla/Pima-Indian-Diabetes-Dataset/blob/master/diabetes.csv)
the first time it runs and caches the trained pipeline. No file upload is required.
Enter example values only. The demo is for education and should never inform a diagnosis
or treatment decision.

The notebook scaled the full dataset before splitting it. This project fits
its scaler and median imputer using the training split. Zeros in glucose,
blood pressure, skinfold thickness, insulin, and BMI are treated as missing.
These preprocessing changes can change the scores and predictions.

## Run locally

Use Python 3.12. Open a terminal in the extracted folder and run:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Click **Predict** to try the notebook's prefilled example. Open **Model evaluation**
to see the test scores and confusion matrix.

## Deploy on Streamlit Community Cloud

1. Put `app.py`, `model.py`, `diabetes.csv`, and `requirements.txt` at the root
   of a GitHub repository.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and
   choose **Create app**.
3. Select the repository and branch. Set the main file path to `app.py`.
4. Choose Python 3.12 under **Advanced settings** and click **Deploy**.
5. Open the resulting `.streamlit.app` URL and try **Predict**.

[Official deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
