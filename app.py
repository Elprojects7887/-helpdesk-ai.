from pathlib import Path

import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# Page setup
st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 HelpDesk AI")

st.write(
    "Welcome to HelpDesk AI! This app uses machine learning "
    "to classify support requests into Technology, Billing, "
    "or Account Access."
)

st.divider()


# Load and validate dataset
@st.cache_data
def load_data(csv_contents):
    from io import StringIO

    data = pd.read_csv(StringIO(csv_contents))

    # Check required columns
    if not {"request", "category"}.issubset(data.columns):
        raise ValueError(
            "Your CSV must contain request and category columns."
        )

    # Check for missing or blank values
    if data[["request", "category"]].isna().any().any():
        raise ValueError(
            "The CSV contains missing values. Please fix the dataset."
        )

    if (
        data["request"].astype(str).str.strip().eq("").any()
        or data["category"].astype(str).str.strip().eq("").any()
    ):
        raise ValueError(
            "The CSV contains blank values. Please fix the dataset."
        )

    # Check exact dataset size
    if len(data) != 90:
        raise ValueError(
            "The dataset must contain exactly 90 requests."
        )

    # Check category counts
    expected_counts = {
        "Technology": 30,
        "Billing": 30,
        "Account Access": 30
    }

    actual_counts = data["category"].value_counts().to_dict()

    if actual_counts != expected_counts:
        raise ValueError(
            "The dataset must have 30 Technology, "
            "30 Billing, and 30 Account Access requests."
        )

    return data


# Train and evaluate the AI model
@st.cache_resource
def train_model(csv_contents):
    from io import StringIO

    data = pd.read_csv(StringIO(csv_contents))

    X = data["request"]
    y = data["category"]

    # Split data into training and testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Create machine learning pipeline
    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    # Train using training data only
    model.fit(X_train, y_train)

    # Evaluate using testing data
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy, len(X_test)


# Find CSV file in the same folder as app.py
csv_path = Path(__file__).parent / "tickets.csv"


if not csv_path.exists():
    st.error(
        "⚠️ tickets.csv was not found. "
        "Please place tickets.csv in the same folder as app.py."
    )
    st.stop()


try:
    csv_contents = csv_path.read_text(encoding="utf-8")

    # Load dataset
    data = load_data(csv_contents)

    # Train model
    model, accuracy, test_examples = train_model(csv_contents)

except Exception as error:
    st.error(
        f"⚠️ Unable to load or train the AI model: {error}"
    )
    st.stop()


# Dataset information
st.header("📊 Dataset Information")

counts = data["category"].value_counts()

col1, col2, col3 = st.columns(3)

col1.metric("Technology", counts["Technology"])
col2.metric("Billing", counts["Billing"])
col3.metric("Account Access", counts["Account Access"])

st.write(f"**Total requests:** {len(data)}")

st.divider()


# Model performance
st.header("🧠 Model Performance")

col1, col2 = st.columns(2)

col1.metric("Test Accuracy", f"{accuracy:.1%}")
col2.metric("Test Examples", test_examples)

st.caption(
    "Accuracy measures how often the model correctly classified "
    "the fictional test requests. It does not measure confidence "
    "in an individual prediction."
)

st.divider()


# Request classification
st.header("🔎 Classify a Support Request")

st.write(
    "Enter a support request below and let the AI predict its category."
)

user_request = st.text_area(
    "Enter your support request:",
    height=150,
    placeholder="Example: My computer keeps freezing when I open applications..."
)

if st.button("Classify Request", type="primary", use_container_width=True):

    if not user_request.strip():
        st.warning("Please enter a support request before classifying.")

    else:
        prediction = model.predict([user_request])[0]

        st.success("Request classified successfully!")

        st.subheader("Predicted Category")

        st.markdown(
            f"## 📌 {prediction}"
        )


st.divider()


# Example requests
st.header("💡 Example Requests")

st.write("Try entering one of these examples:")

st.markdown("""
- **Technology:** My laptop keeps crashing when I open programs.
- **Billing:** I was charged twice for my monthly subscription.
- **Account Access:** I forgot my password and cannot sign in.
""")


st.divider()


# How it works
st.header("⚙️ How It Works")

st.markdown("""
1. **Dataset:** The app loads 90 fictional support requests.
2. **Training:** The AI learns patterns from 80% of the data.
3. **Testing:** The remaining 20% is used to evaluate the model.
4. **TF-IDF:** Converts request words into numerical information.
5. **Logistic Regression:** Learns to classify the requests.
6. **Prediction:** The AI predicts a category for a new request.
""")


st.divider()


# Disclaimer
st.info(
    "Classroom prototype trained on fictional examples. "
    "Predictions may be incorrect. "
    "Unrelated requests may still receive a category."
)