from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# -----------------------------------------------------------------------------
# App configuration and model settings
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Insurance Charges Predictor",
    page_icon="📊",
    layout="wide",
)

DATA_PATH = Path(__file__).resolve().parent / "insurance.csv"
REQUIRED_COLUMNS = ["age", "sex", "bmi", "children", "smoker", "region", "charges"]
FEATURE_COLUMNS = [
    "age",
    "is_female",
    "bmi",
    "children",
    "is_smoker",
    "region_southeast",
    "bmi_category_Obese",
    "region_northwest",
]
SCALED_COLUMNS = ["age", "bmi", "children"]


@st.cache_resource(show_spinner="Loading data and training the model...")
def load_and_train_model(csv_path: str):
    """Load the CSV, prepare the notebook's selected features, and train a model.

    The scaler is fitted on the training split only. This avoids the data leakage
    caused by fitting StandardScaler before train_test_split in the original
    notebook.
    """
    data = pd.read_csv(csv_path)

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing_columns:
        raise ValueError(
            "The CSV is missing these required columns: " + ", ".join(missing_columns)
        )

    data = data[REQUIRED_COLUMNS].copy()

    for column in ["age", "bmi", "children", "charges"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.dropna(subset=REQUIRED_COLUMNS).drop_duplicates().copy()
    if len(data) < 20:
        raise ValueError("The dataset has too few valid rows to train a useful demo model.")

    # Re-create the feature columns used in the uploaded notebook.
    data["is_female"] = (data["sex"].astype(str).str.lower() == "female").astype(int)
    data["is_smoker"] = (data["smoker"].astype(str).str.lower() == "yes").astype(int)
    data["region_southeast"] = (data["region"].astype(str).str.lower() == "southeast").astype(int)
    data["region_northwest"] = (data["region"].astype(str).str.lower() == "northwest").astype(int)

    # The notebook's BMI bins put values above 29.9 in the Obese category.
    data["bmi_category_Obese"] = (data["bmi"] > 29.9).astype(int)

    X = data[FEATURE_COLUMNS].copy()
    y = data["charges"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[SCALED_COLUMNS] = scaler.fit_transform(X_train[SCALED_COLUMNS])
    X_test_scaled[SCALED_COLUMNS] = scaler.transform(X_test[SCALED_COLUMNS])

    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    predictions = model.predict(X_test_scaled)
    test_r2 = r2_score(y_test, predictions)
    n = len(y_test)
    p = X_test_scaled.shape[1]
    adjusted_r2 = (
        1 - ((1 - test_r2) * (n - 1) / (n - p - 1))
        if n > p + 1
        else float("nan")
    )

    return model, scaler, data, float(test_r2), float(adjusted_r2)


def make_prediction(model, scaler, age, sex, bmi, children, smoker, region):
    """Build one input row using the same feature order as model training."""
    row = pd.DataFrame(
        [
            {
                "age": age,
                "is_female": int(sex == "Female"),
                "bmi": bmi,
                "children": children,
                "is_smoker": int(smoker == "Yes"),
                "region_southeast": int(region == "southeast"),
                "bmi_category_Obese": int(bmi > 29.9),
                "region_northwest": int(region == "northwest"),
            }
        ],
        columns=FEATURE_COLUMNS,
    )
    row[SCALED_COLUMNS] = scaler.transform(row[SCALED_COLUMNS])
    return float(model.predict(row)[0])


# -----------------------------------------------------------------------------
# Page header
# -----------------------------------------------------------------------------
st.title("📊 Insurance Charges Predictor")
st.write(
    "Enter a few details to get a model-based estimate of insurance charges. "
    "This app uses the Linear Regression model from the project, with its selected features."
)

if not DATA_PATH.exists():
    st.error("I couldn't find **insurance.csv** in the app folder.")
    st.info(
        "Place your original `insurance.csv` file in the same folder as `app.py`, "
        "then run the app again. The CSV must contain: age, sex, bmi, children, "
        "smoker, region, and charges."
    )
    st.stop()

try:
    model, scaler, data, test_r2, adjusted_r2 = load_and_train_model(str(DATA_PATH))
except Exception as error:
    st.error(f"The model could not be loaded: {error}")
    st.stop()


# -----------------------------------------------------------------------------
# Tabs
# -----------------------------------------------------------------------------
predict_tab, overview_tab = st.tabs(["Make a Prediction", "Model Overview"])

with predict_tab:
    st.subheader("Enter the person's details")
    st.caption(
        "The input limits below follow the ranges in the supplied dataset. "
        "Predictions outside the training data's ranges may be unreliable."
    )

    with st.form("insurance_prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input("Age", min_value=18, max_value=64, value=30, step=1)
            sex = st.selectbox("Sex", ["Female", "Male"])
            bmi_min = float(data["bmi"].min())
            bmi_max = float(data["bmi"].max())
            bmi = st.number_input(
                "BMI",
                min_value=bmi_min,
                max_value=bmi_max,
                value=float(np.clip(30.0, bmi_min, bmi_max)),
                step=0.1,
                format="%.1f",
            )

        with col2:
            children_min = int(data["children"].min())
            children_max = int(data["children"].max())
            children = st.number_input(
                "Number of children",
                min_value=max(0, children_min),
                max_value=max(0, children_max),
                value=0,
                step=1,
            )
            smoker = st.selectbox("Smoker", ["No", "Yes"])
            region = st.selectbox(
                "Region",
                ["northeast", "northwest", "southeast", "southwest"],
            )

        submitted = st.form_submit_button("Predict insurance charges", type="primary")

    if submitted:
        estimate = make_prediction(model, scaler, age, sex, bmi, children, smoker, region)
        st.divider()
        st.subheader("Estimated insurance charges")
        st.metric("Predicted Insurance Amount", f"${estimate:,.2f}")
        st.caption(
            "This is a statistical estimate from the project dataset, not an actual "
            "insurance quotation or a medical assessment."
        )
        if estimate < 0:
            st.warning(
                "The model returned a negative estimate. Linear Regression can do this; "
                "treat it as a model limitation, not a real-world price."
            )

with overview_tab:
    st.subheader("About this model")
    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("Rows used", f"{len(data):,}")
    metric2.metric("Test R²", f"{test_r2:.3f}")
    metric3.metric("Adjusted R²", f"{adjusted_r2:.3f}")

    st.markdown("**Algorithm:** Linear Regression  ")
    st.markdown("**Train-test split:** 80% training and 20% testing  ")
    st.markdown("**Selected input features:** age, sex, BMI, children, smoking status, region, and BMI category.")

    st.markdown("#### Average charges by smoking status")
    avg_by_smoker = (
        data.assign(smoker_label=data["smoker"].astype(str).str.lower())
        .groupby("smoker_label")["charges"]
        .mean()
        .rename(index={"no": "Non-smoker", "yes": "Smoker"})
    )
    st.bar_chart(avg_by_smoker)

    with st.expander("What happens when you click Predict?"):
        st.write(
            "The app converts the selected values into the same model features used "
            "during training. It scales age, BMI, and number of children, then sends "
            "those values to the trained Linear Regression model."
        )

st.divider()
st.caption(
    "Student project demonstration. The prediction depends on the quality and limits "
    "of the supplied dataset. It should not be used to make real insurance or health decisions."
)
