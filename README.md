# Insurance Charges Predictor (Streamlit)

This folder adds a Streamlit frontend to the Linear Regression insurance-charges project.

## Files

- `app.py` — Streamlit interface and model-training code.
- `requirements.txt` — Python packages needed to run the app.
- `insurance.csv` — **Add your dataset here.** It is not included because it was not part of the uploaded code text.

## 1. Keep the files together

Put `app.py`, `requirements.txt`, and your original `insurance.csv` in the same folder.

The CSV must contain these columns:

`age, sex, bmi, children, smoker, region, charges`

## 2. Open the folder in VS Code

Open VS Code, choose **File → Open Folder**, and select this project folder. Open the VS Code terminal using **Terminal → New Terminal**.

## 3. Install the required packages

Run:

```bash
python -m pip install -r requirements.txt
```

## 4. Start the Streamlit app

Run:

```bash
python -m streamlit run app.py
```

Streamlit will show a local address in the terminal and usually open the app in your browser. If it does not open automatically, Ctrl-click or copy the `http://localhost:8501` address into your browser.

## 5. Use the app

1. Open **Make a Prediction**.
2. Enter age, sex, BMI, number of children, smoking status, and region.
3. Click **Predict insurance charges**.
4. Open **Model Overview** to see the test metrics and a simple chart.

To stop the app, return to the terminal and press `Ctrl + C`.

## Notes about the model code

The app keeps the selected feature set from the uploaded notebook. It makes two preprocessing corrections:

- `StandardScaler` is fitted on the training data only, rather than on the full dataset before the train-test split.
- BMI and charges remain decimal values; the app does not cast the entire cleaned dataset to integers and truncate them.

The notebook selected its final features before the train-test split. For a rigorous model evaluation, that feature-selection process should also be repeated using training data only (or within cross-validation). The displayed R² is therefore a useful project-demo metric, not proof of production-level performance.

The CSV is required because the uploaded text contained notebook code and outputs, but not the actual dataset file or a saved trained model.
