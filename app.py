from pathlib import Path
from io import StringIO

import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 HelpDesk AI")

st.write(
    "HelpDesk AI is a beginner-friendly support ticket classifier. "
    "Enter a support request, and the AI will predict whether it belongs "
    "to Technology, Billing, or Account Access."
)

st.divider()


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

DATA_FILE = Path(__file__).parent / "tickets.csv"

if not DATA_FILE.exists():
    st.error(
        "We couldn't find tickets.csv. Please place your existing "
        "tickets.csv file in the same folder as app.py."
    )
    st.stop()

try:
    csv_contents = DATA_FILE.read_text(encoding="utf-8")
except OSError:
    st.error(
        "There was a problem reading tickets.csv. "
        "Please check that the file is accessible."
    )
    st.stop()


# --------------------------------------------------
# TRAIN AND EVALUATE MODEL
# --------------------------------------------------

@st.cache_resource
def train_and_evaluate(csv_text):

    try:
        data = pd.read_csv(StringIO(csv_text))
    except Exception:
        raise ValueError(
            "The CSV file could not be read. Please check its formatting."
        )

    # Check required columns
    required_columns = ["request", "category"]

    if not all(column in data.columns for column in required_columns):
        raise ValueError(
            "Your dataset must contain these two columns: "
            "request and category."
        )

    # Keep only the required columns
    data = data[required_columns].copy()

    # Check for missing values
    if data.isnull().any().any():
        raise ValueError(
            "Your dataset contains missing values. "
            "Please make sure every request has a category."
        )

    # Remove accidental whitespace around values
    data["request"] = data["request"].astype(str).str.strip()
    data["category"] = data["category"].astype(str).str.strip()

    # Check for blank values
    if (data["request"] == "").any() or (data["category"] == "").any():
        raise ValueError(
            "Your dataset contains blank requests or categories. "
            "Please fill in all entries."
        )

    # Expected category counts
    expected_counts = {
        "Technology": 30,
        "Billing": 30,
        "Account Access": 30
    }

    actual_counts = data["category"].value_counts().to_dict()

    # Check total number of requests
    if len(data) != 90:
        raise ValueError(
            f"Your dataset must contain exactly 90 requests. "
            f"Currently, it contains {len(data)}."
        )

    # Check category counts
    if actual_counts != expected_counts:
        raise ValueError(
            "Your dataset must contain exactly 30 Technology, "
            "30 Billing, and 30 Account Access requests."
        )

    # Separate requests and categories
    X = data["request"]
    y = data["category"]

    # Split into training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Create the machine learning pipeline
    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    # Train using training data only
    model.fit(X_train, y_train)

    # Evaluate using testing data
    test_predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, test_predictions)

    # Return model and evaluation information
    return (
        model,
        expected_counts,
        accuracy,
        len(X_test)
    )


# --------------------------------------------------
# VALIDATE DATA AND TRAIN MODEL
# --------------------------------------------------

try:
    model, category_counts, accuracy, test_examples = (
        train_and_evaluate(csv_contents)
    )

except ValueError as error:
    st.error(f"Dataset Error: {error}")
    st.stop()

except Exception:
    st.error(
        "Something went wrong while preparing the AI model. "
        "Please check your dataset and try again."
    )
    st.stop()


# --------------------------------------------------
# DATASET AND MODEL INFORMATION
# --------------------------------------------------

st.header("Dataset Overview")

st.write(
    "The AI learns from the support requests in your existing CSV dataset."
)

counts_table = pd.DataFrame({
    "Category": list(category_counts.keys()),
    "Number of Requests": list(category_counts.values())
})

st.table(counts_table)

st.subheader("Model Evaluation")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        label="Test Accuracy",
        value=f"{accuracy * 100:.2f}%"
    )

with col2:
    st.metric(
        label="Test Examples",
        value=test_examples
    )

st.caption(
    "Accuracy measures how often the model correctly classified "
    "the fictional test examples. It does not represent confidence "
    "in an individual prediction or guarantee real-world performance."
)

st.divider()


# --------------------------------------------------
# REQUEST CLASSIFICATION
# --------------------------------------------------

st.header("Classify a Support Request")

st.write(
    "Describe the customer's problem below. "
    "The AI will predict the most likely support category."
)

user_request = st.text_area(
    "Enter a support request:",
    height=180,
    placeholder="Example: My computer keeps freezing whenever I open applications..."
)

if st.button("Classify Request", type="primary", use_container_width=True):

    if not user_request.strip():
        st.warning(
            "Please enter a support request before clicking Classify Request."
        )

    else:
        prediction = model.predict([user_request.strip()])[0]

        st.subheader("Prediction")

        st.success(f"Predicted Category: {prediction}")

        st.write(
            "This category is the model's best prediction based on "
            "the fictional examples it learned from."
        )


# --------------------------------------------------
# EXAMPLE REQUESTS
# --------------------------------------------------

st.divider()

st.header("Example Requests")

st.write("Here are three examples of requests you can try:")

st.markdown("""
1. **Technology:** My laptop keeps crashing whenever I open multiple programs.

2. **Billing:** I was charged twice for the same monthly subscription.

3. **Account Access:** I forgot my password and cannot sign in to my account.
""")


# --------------------------------------------------
# HOW IT WORKS
# --------------------------------------------------

st.divider()

st.header("How It Works")

st.markdown("""
**1. Dataset**

The app reads your existing `tickets.csv` file, which contains
90 fictional support requests.

**2. Training**

The dataset is divided into 80% training data and 20% testing data.
The AI learns from the training examples.

**3. Text Processing**

TF-IDF converts written support requests into numerical information
that the machine learning model can understand.

**4. Classification**

Logistic Regression learns patterns in the examples and predicts
one of three categories:

- Technology
- Billing
- Account Access

**5. Evaluation**

The app tests the trained model using examples it did not train on
and displays its test accuracy.
""")


# --------------------------------------------------
# DISCLAIMER
# --------------------------------------------------

st.divider()

st.info(
    "Classroom prototype trained on fictional examples. "
    "Predictions may be incorrect. "
    "Unrelated requests may still receive a category."
)

st.caption(
    "User requests are processed locally for classification. "
    "This app does not save submitted requests or send them to external services."
)