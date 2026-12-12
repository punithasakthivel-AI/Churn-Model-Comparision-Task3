
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    GridSearchCV
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

warnings.filterwarnings("ignore")

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Churn Model Intelligence | EdVyro",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================================================
# PROJECT SETTINGS
# ==================================================

PROJECT_FOLDER = Path(__file__).resolve().parent

GITHUB_URL = "https://github.com/punithasakthivel-AI"
LINKEDIN_URL = "https://www.linkedin.com/in/punithasri-sakthivel-025186384/"

# ==================================================
# CUSTOM DESIGN
# ==================================================

st.markdown("""
<style>
.stApp {
    background-color: #0b1120;
    color: #f1f5f9;
}

[data-testid="stSidebar"] {
    background-color: #111c2e;
}

[data-testid="stSidebar"] * {
    color: #e2e8f0;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #f8fafc;
}

.subtitle {
    color: #94a3b8;
    font-size: 15px;
    margin-bottom: 25px;
}

.section-title {
    color: #38bdf8;
    font-size: 23px;
    font-weight: 700;
}

.info-card {
    background: #142238;
    border-left: 4px solid #38bdf8;
    padding: 18px;
    border-radius: 8px;
    margin-bottom: 14px;
}

.metric-card {
    background: #17243a;
    border: 1px solid #263b58;
    padding: 16px;
    border-radius: 12px;
}

a.project-button {
    display: inline-block;
    padding: 11px 19px;
    border-radius: 8px;
    text-decoration: none;
    font-weight: 700;
    margin-right: 10px;
    margin-bottom: 12px;
}

a.github-button {
    background: #22c55e;
    color: #07111f;
}

a.linkedin-button {
    background: #2563eb;
    color: white;
}

div[data-testid="stMetric"] {
    background: #17243a;
    border: 1px solid #263b58;
    padding: 15px;
    border-radius: 10px;
}

h1, h2, h3 {
    color: #f8fafc;
}

.stDataFrame {
    border: 1px solid #263b58;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

# ==================================================
# LOAD DATASET AUTOMATICALLY
# ==================================================

@st.cache_data
def load_dataset():

    csv_files = list(PROJECT_FOLDER.glob("*.csv"))

    matching_files = [
        file for file in csv_files
        if "subscription" in file.name.lower()
        and "churn" in file.name.lower()
    ]

    if not matching_files:
        return None, None

    selected_file = matching_files[0]

    try:
        data = pd.read_csv(selected_file)
        return data, selected_file.name

    except Exception:
        return None, None


df, dataset_name = load_dataset()

# ==================================================
# FIND TARGET COLUMN
# ==================================================

def find_target(data):

    possible_targets = [
        "churned",
        "churn",
        "is_churned",
        "customer_churn",
        "exited"
    ]

    columns = {
        str(col).strip().lower(): col
        for col in data.columns
    }

    for target in possible_targets:
        if target in columns:
            return columns[target]

    return None


# ==================================================
# PREPARE TARGET
# ==================================================

def prepare_target(series):

    y = series.copy()

    if pd.api.types.is_numeric_dtype(y):

        y = pd.to_numeric(y, errors="coerce")
        unique_values = sorted(y.dropna().unique())

        if len(unique_values) != 2:
            raise ValueError(
                "Churn target must contain exactly two classes."
            )

        if set(unique_values) == {0, 1}:
            return y.astype("Int64").astype(int)

        mapping = {
            unique_values[0]: 0,
            unique_values[1]: 1
        }

        return y.map(mapping).astype("Int64").astype(int)

    y = y.astype(str).str.strip().str.lower()

    mapping = {
        "yes": 1,
        "no": 0,
        "true": 1,
        "false": 0,
        "churned": 1,
        "not churned": 0,
        "1": 1,
        "0": 0
    }

    converted = y.map(mapping)

    if converted.isna().any():
        unique_values = sorted(y.dropna().unique())

        if len(unique_values) != 2:
            raise ValueError(
                "Churn target must contain exactly two classes."
            )

        mapping = {
            unique_values[0]: 0,
            unique_values[1]: 1
        }

        converted = y.map(mapping)

    return converted.astype(int)


# ==================================================
# TRAIN MODELS AND EVALUATE
# ==================================================

def train_models(data):

    target = find_target(data)

    if target is None:
        raise ValueError(
            "Target column not found. Expected churned."
        )

    working_data = data.copy()
    working_data = working_data.drop_duplicates()
    working_data = working_data.dropna(subset=[target])

    y = prepare_target(working_data[target])

    id_columns = [
        col for col in working_data.columns
        if str(col).strip().lower() in [
            "customer_id",
            "customerid",
            "id",
            "subscriber_id"
        ]
    ]

    X = working_data.drop(
        columns=[target] + id_columns,
        errors="ignore"
    )

    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)

    if X.shape[1] == 0:
        raise ValueError("No feature columns available.")

    if y.nunique() != 2:
        raise ValueError("Target must have two classes.")

    numeric_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    transformers = []

    if numeric_features:
        transformers.append(
            ("numeric", numeric_pipeline, numeric_features)
        )

    if categorical_features:
        transformers.append(
            ("categorical", categorical_pipeline, categorical_features)
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=42
        ),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=5,
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=42
        )
    }

    results = []
    trained_models = {}
    cv_results = {}

    for name, model in models.items():

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", model)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]

        cv_scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="f1",
            n_jobs=-1
        )

        metrics = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "F1 Score": f1_score(
                y_test, predictions, zero_division=0
            ),
            "ROC-AUC": roc_auc_score(y_test, probabilities),
            "CV F1 Mean": cv_scores.mean()
        }

        results.append(metrics)
        trained_models[name] = pipeline
        cv_results[name] = cv_scores

    # RANDOM FOREST GRID SEARCH

    rf_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            random_state=42,
            class_weight="balanced"
        ))
    ])

    parameter_grid = {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [5, 10]
    }

    grid_search = GridSearchCV(
        estimator=rf_pipeline,
        param_grid=parameter_grid,
        cv=cv,
        scoring="f1",
        n_jobs=-1,
        return_train_score=True
    )

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    best_predictions = best_model.predict(X_test)
    best_probabilities = best_model.predict_proba(X_test)[:, 1]

    tuned_metrics = {
        "Model": "Tuned Random Forest",
        "Accuracy": accuracy_score(y_test, best_predictions),
        "Precision": precision_score(
            y_test, best_predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, best_predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, best_predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, best_probabilities),
        "CV F1 Mean": grid_search.best_score_
    }

    results.append(tuned_metrics)

    comparison = pd.DataFrame(results)

    return {
        "target": target,
        "X": X,
        "y": y,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "comparison": comparison,
        "models": trained_models,
        "best_model": best_model,
        "best_predictions": best_predictions,
        "best_probabilities": best_probabilities,
        "grid_search": grid_search,
        "cv_results": cv_results,
        "tuned_metrics": tuned_metrics
    }


# ==================================================
# SIDEBAR NAVIGATION
# ==================================================

st.sidebar.markdown("# EDVYRO")
st.sidebar.caption("AI & Machine Learning Internship")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Model Comparison",
        "Cross Validation",
        "Hyperparameter Tuning",
        "Best Model & Recommendation",
        "Dataset Explorer"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### PROJECT DETAILS")
st.sidebar.write("**Project:** Churn Prediction")
st.sidebar.write("**Task:** Model Comparison and Tuning")
st.sidebar.write("**Models:** 3 Classification Models")
st.sidebar.write("**Validation:** 5-Fold Cross Validation")
st.sidebar.markdown("---")
st.sidebar.caption(
    "Built with Python, Streamlit and Machine Learning."
)

# ==================================================
# CHECK DATASET
# ==================================================

st.markdown(
    '<div class="main-title">EDVYRO | CHURN MODEL INTELLIGENCE</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Model Comparison, Cross Validation '
    '& Hyperparameter Tuning Dashboard</div>',
    unsafe_allow_html=True
)

if df is None:

    st.error("Subscription Churn CSV file was not found.")

    st.info(
        "Keep Subscription churn sample.csv in the same folder "
        "as app.py."
    )

    st.stop()

target_column = find_target(df)

if target_column is None:

    st.error("Churn target column was not found.")

    st.write("Available columns:", list(df.columns))

    st.stop()

# ==================================================
# MODEL TRAINING
# ==================================================

try:

    with st.spinner(
        "Training machine learning models. Please wait..."
    ):
        results = train_models(df)

except Exception as error:

    st.error(f"Model training failed: {error}")
    st.stop()

comparison = results["comparison"]

best_row = comparison.sort_values(
    by="F1 Score",
    ascending=False
).iloc[0]

# ==================================================
# PAGE 1: OVERVIEW
# ==================================================

if page == "Overview":

    st.title("Welcome to Churn Model Intelligence")

    st.write(
        "An interactive machine learning dashboard designed "
        "to compare classification models and identify an "
        "effective customer churn prediction approach."
    )

    st.markdown(
        f"""
        <a class="project-button github-button"
        href="{GITHUB_URL}" target="_blank">
        GitHub Profile ↗
        </a>

        <a class="project-button linkedin-button"
        href="{LINKEDIN_URL}" target="_blank">
        LinkedIn Profile ↗
        </a>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.subheader("Executive Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Customers",
        f"{len(results['y']):,}"
    )

    c2.metric(
        "Churned Customers",
        f"{int(results['y'].sum()):,}"
    )

    c3.metric(
        "Models Evaluated",
        "4"
    )

    c4.metric(
        "Validation",
        "5-Fold"
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Customer Churn Distribution")

        counts = results["y"].value_counts().sort_index()

        churn_data = pd.DataFrame({
            "Customer Status": [
                "Not Churned" if i == 0 else "Churned"
                for i in counts.index
            ],
            "Customers": counts.values
        })

        st.bar_chart(
            churn_data.set_index("Customer Status")
        )

    with right:

        st.subheader("Model F1 Score Comparison")

        st.bar_chart(
            comparison.set_index("Model")[["F1 Score"]]
        )

    st.divider()

    st.subheader("Project Workflow")

    st.markdown("""
    <div class="info-card">
    <b>01 | Data Preparation</b><br>
    Dataset loading, duplicate removal and missing-value handling.
    </div>

    <div class="info-card">
    <b>02 | Model Training</b><br>
    Logistic Regression, Decision Tree and Random Forest.
    </div>

    <div class="info-card">
    <b>03 | Model Evaluation</b><br>
    Accuracy, Precision, Recall, F1 Score and ROC-AUC.
    </div>

    <div class="info-card">
    <b>04 | Cross Validation</b><br>
    Stratified five-fold cross-validation.
    </div>

    <div class="info-card">
    <b>05 | Hyperparameter Tuning</b><br>
    Grid Search optimization for Random Forest.
    </div>
    """, unsafe_allow_html=True)

    st.caption(
        "Build with Python, Streamlit and Machine Learning."
    )

# ==================================================
# PAGE 2: MODEL COMPARISON
# ==================================================

elif page == "Model Comparison":

    st.title("Model Performance Comparison")

    st.write(
        "All models use the same training and testing split."
    )

    st.subheader("Evaluation Metrics")

    st.dataframe(
        comparison.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Compare Model Metrics")

    selected_metric = st.selectbox(
        "Choose Evaluation Metric",
        [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC",
            "CV F1 Mean"
        ]
    )

    st.bar_chart(
        comparison.set_index("Model")[[selected_metric]]
    )

    st.divider()

    st.subheader("Model Ranking")

    ranking = comparison.sort_values(
        by="F1 Score",
        ascending=False
    )

    ranking = ranking[
        ["Model", "F1 Score", "Precision", "Recall", "ROC-AUC"]
    ].reset_index(drop=True)

    ranking.index = ranking.index + 1

    st.dataframe(
        ranking.round(4),
        use_container_width=True
    )

# ==================================================
# PAGE 3: CROSS VALIDATION
# ==================================================

elif page == "Cross Validation":

    st.title("5-Fold Cross Validation")

    st.write(
        "Stratified 5-fold cross-validation evaluates model "
        "consistency using the training dataset."
    )

    for model_name, scores in results["cv_results"].items():

        st.subheader(model_name)

        c1, c2 = st.columns(2)

        c1.metric(
            "Mean F1 Score",
            f"{scores.mean():.4f}"
        )

        c2.metric(
            "Standard Deviation",
            f"{scores.std():.4f}"
        )

        fold_table = pd.DataFrame({
            "Fold": [
                "Fold 1",
                "Fold 2",
                "Fold 3",
                "Fold 4",
                "Fold 5"
            ],
            "F1 Score": scores
        })

        st.dataframe(
            fold_table.round(4),
            use_container_width=True,
            hide_index=True
        )

        st.bar_chart(
            fold_table.set_index("Fold")
        )

        st.divider()

# ==================================================
# PAGE 4: HYPERPARAMETER TUNING
# ==================================================

elif page == "Hyperparameter Tuning":

    st.title("Random Forest Hyperparameter Tuning")

    st.write(
        "GridSearchCV evaluates different Random Forest "
        "configurations using five-fold cross-validation."
    )

    grid = results["grid_search"]

    st.subheader("All Parameter Settings Tested")

    tuning_table = pd.DataFrame(grid.cv_results_)

    tuning_table = tuning_table[
        [
            "param_classifier__n_estimators",
            "param_classifier__max_depth",
            "mean_test_score",
            "std_test_score",
            "rank_test_score"
        ]
    ].copy()

    tuning_table.columns = [
        "Number of Trees",
        "Maximum Depth",
        "Mean CV F1 Score",
        "Standard Deviation",
        "Rank"
    ]

    st.dataframe(
        tuning_table.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Best Parameters")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Number of Trees",
        grid.best_params_["classifier__n_estimators"]
    )

    c2.metric(
        "Maximum Depth",
        grid.best_params_["classifier__max_depth"]
    )

    c3.metric(
        "Best CV F1 Score",
        f"{grid.best_score_:.4f}"
    )

    st.success(
        "Best Random Forest configuration identified."
    )

    st.subheader("Grid Search F1 Score")

    st.bar_chart(
        tuning_table.set_index("Rank")[["Mean CV F1 Score"]]
    )

# ==================================================
# PAGE 5: BEST MODEL AND RECOMMENDATION
# ==================================================

elif page == "Best Model & Recommendation":

    st.title("Best Model & Business Recommendation")

    st.subheader("Best Performing Model")

    st.success(
        f"Best model based on test F1 Score: {best_row['Model']}"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Accuracy",
        f"{best_row['Accuracy']:.4f}"
    )

    c2.metric(
        "Precision",
        f"{best_row['Precision']:.4f}"
    )

    c3.metric(
        "Recall",
        f"{best_row['Recall']:.4f}"
    )

    c4.metric(
        "F1 Score",
        f"{best_row['F1 Score']:.4f}"
    )

    st.divider()

    st.subheader("Confusion Matrix")

    matrix = confusion_matrix(
        results["y_test"],
        results["best_predictions"]
    )

    fig, ax = plt.subplots(figsize=(6, 4))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Not Churned", "Churned"],
        yticklabels=["Not Churned", "Churned"],
        ax=ax
    )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Tuned Random Forest Confusion Matrix")

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    st.subheader("Classification Report")

    report = classification_report(
        results["y_test"],
        results["best_predictions"],
        output_dict=True,
        zero_division=0
    )

    st.dataframe(
        pd.DataFrame(report).transpose().round(4),
        use_container_width=True
    )

    st.divider()

    st.subheader("Recommendation for Retention Team")

    st.write(
        f"""
        Based on the evaluated test results, **{best_row['Model']}**
        achieved the highest F1 Score among the four evaluated
        configurations. The retention team can consider this model
        as a candidate for identifying customers who may leave the
        service. Recall should also be considered because missing
        customers who are likely to churn can reduce the effectiveness
        of retention activities. Before real-world deployment, the
        model should be tested with fresh customer data and its
        performance monitored regularly.
        """
    )

# ==================================================
# PAGE 6: DATASET EXPLORER
# ==================================================

elif page == "Dataset Explorer":

    st.title("Dataset Explorer")

    st.write(
        "Explore the subscription churn dataset used for model training."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Total Rows",
        f"{len(df):,}"
    )

    c2.metric(
        "Total Columns",
        f"{len(df.columns):,}"
    )

    c3.metric(
        "Missing Values",
        f"{int(df.isnull().sum().sum()):,}"
    )

    st.divider()

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(20),
        use_container_width=True
    )

    st.divider()

    st.subheader("Column Information")

    column_info = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isnull().sum().values,
        "Unique Values": df.nunique().values
    })

    st.dataframe(
        column_info,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Statistical Summary")

    st.dataframe(
        df.describe(include="all").transpose(),
        use_container_width=True
    )

    st.divider()

    st.subheader("Missing Values by Column")

    missing = df.isnull().sum()

    missing = missing[missing > 0]

    if len(missing) > 0:

        missing_df = pd.DataFrame({
            "Column": missing.index,
            "Missing Values": missing.values
        })

        st.bar_chart(
            missing_df.set_index("Column")
        )

    else:

        st.success("No missing values found in the dataset.")

# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "EdVyro AI & Machine Learning | Churn Model Comparison "
    "and Tuning | Python • Streamlit • Scikit-learn"
)
