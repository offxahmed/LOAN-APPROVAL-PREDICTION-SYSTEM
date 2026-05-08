import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# ──────────────────────────────────────────────────────────────
# 1. Load Data
# ──────────────────────────────────────────────────────────────
def load_data(train_path, test_path):
    """Load training and test CSV files using pandas."""
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    return train_df, test_df


# ──────────────────────────────────────────────────────────────
# 2. Exploratory Data Analysis (EDA)
# ──────────────────────────────────────────────────────────────
def exploratory_data_analysis(df):
    """Perform and display basic EDA on the training data."""
    print("=" * 60)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    print(f"\nDataset Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"\nColumn Types:\n{df.dtypes}\n")

    # Missing values
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    missing_info = pd.DataFrame({"Missing": missing, "Percent": missing_pct})
    print("Missing Values:")
    print(missing_info[missing_info["Missing"] > 0])

    # Target distribution
    print(f"\nLoan Status Distribution:")
    status_counts = df["Loan_Status"].value_counts()
    for val, cnt in status_counts.items():
        print(f"  {val}: {cnt} ({cnt / len(df) * 100:.1f}%)")

    # Numerical summary
    print(f"\nNumerical Feature Summary:")
    print(df.describe().round(2))

    # Categorical summary
    cat_cols = df.select_dtypes(include="object").columns.drop("Loan_ID")
    print(f"\nCategorical Feature Distributions:")
    for col in cat_cols:
        if col == "Loan_Status":
            continue
        print(f"\n  {col}:")
        for val, cnt in df[col].value_counts().items():
            print(f"    {val}: {cnt}")


# ──────────────────────────────────────────────────────────────
# 3. Data Preprocessing
# ──────────────────────────────────────────────────────────────
def preprocess_data(train_df, test_df):
    """
    Handle missing values, encode categoricals, create features,
    and scale numerical columns.
    Returns X_train, y_train, X_test, feature_names, label_encoders
    """
    print("\n" + "=" * 60)
    print("DATA PREPROCESSING")
    print("=" * 60)

    # Separate target
    y_train = train_df["Loan_Status"].map({"Y": 1, "N": 0})

    # Save Loan_IDs for later
    test_ids = test_df["Loan_ID"].copy()

    # Drop Loan_ID from both
    train_df = train_df.drop(columns=["Loan_ID", "Loan_Status"])
    test_df = test_df.drop(columns=["Loan_ID"])

    # Combine for consistent preprocessing
    combined = pd.concat([train_df, test_df], axis=0, ignore_index=True)
    train_len = len(train_df)

    # ---- Handle Dependents '3+' → 3 ----
    combined["Dependents"] = combined["Dependents"].replace("3+", "3")

    # ---- Identify column types ----
    cat_cols = ["Gender", "Married", "Education", "Self_Employed", "Property_Area"]
    num_cols = [
        "Dependents",
        "ApplicantIncome",
        "CoapplicantIncome",
        "LoanAmount",
        "Loan_Amount_Term",
        "Credit_History",
    ]

    # ---- Impute missing values ----
    # Categorical: fill with mode
    cat_imputer = SimpleImputer(strategy="most_frequent")
    combined[cat_cols] = cat_imputer.fit_transform(combined[cat_cols])
    print("✓ Imputed categorical missing values with mode")

    # Numerical: fill with median
    combined[num_cols] = combined[num_cols].apply(pd.to_numeric, errors="coerce")
    num_imputer = SimpleImputer(strategy="median")
    combined[num_cols] = num_imputer.fit_transform(combined[num_cols])
    print("✓ Imputed numerical missing values with median")

    # ---- Feature Engineering ----
    combined["TotalIncome"] = (
        combined["ApplicantIncome"] + combined["CoapplicantIncome"]
    )
    combined["LoanToIncomeRatio"] = combined["LoanAmount"] / (
        combined["TotalIncome"] + 1
    )
    combined["EMI"] = combined["LoanAmount"] / (combined["Loan_Amount_Term"] + 1)
    combined["IncomePerDependent"] = combined["TotalIncome"] / (
        combined["Dependents"].astype(float) + 1
    )
    print("✓ Created TotalIncome, LoanToIncomeRatio, EMI, IncomePerDependent features")

    # ---- Label Encoding for categorical columns ----
    label_encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        combined[col] = le.fit_transform(combined[col].astype(str))
        label_encoders[col] = le
    print("✓ Label-encoded categorical features")

    # ---- Feature Scaling ----
    feature_cols = (
        num_cols
        + cat_cols
        + ["TotalIncome", "LoanToIncomeRatio", "EMI", "IncomePerDependent"]
    )
    scaler = StandardScaler()
    combined[feature_cols] = scaler.fit_transform(combined[feature_cols])
    print("✓ Scaled features with StandardScaler")

    # ---- Split back ----
    X_train = combined.iloc[:train_len][feature_cols].values
    X_test = combined.iloc[train_len:][feature_cols].values

    print(f"\nFinal training features shape: {X_train.shape}")
    print(f"Final test features shape:     {X_test.shape}")

    return X_train, y_train.values, X_test, feature_cols, test_ids


# ──────────────────────────────────────────────────────────────
# 4. Model Training & Evaluation
# ──────────────────────────────────────────────────────────────
def train_and_evaluate(X_train, y_train):
    """
    Train multiple ML models, evaluate with cross-validation,
    and return the best model.
    """
    print("\n" + "=" * 60)
    print("MODEL TRAINING & EVALUATION")
    print("=" * 60)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5, min_samples_split=10, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=7, random_state=42
        ),
    }

    # Split for hold-out evaluation
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )

    best_model = None
    best_model_name = ""
    best_accuracy = 0

    for name, model in models.items():
        print(f"\n── {name} ──")

        # Cross-validation on full training data
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
        print(f"  5-Fold CV Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

        # Fit on train split and evaluate on validation split
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_val)

        acc = accuracy_score(y_val, y_pred)
        prec = precision_score(y_val, y_pred)
        rec = recall_score(y_val, y_pred)
        f1 = f1_score(y_val, y_pred)

        print(f"  Hold-out Accuracy:  {acc:.4f}")
        print(f"  Precision:          {prec:.4f}")
        print(f"  Recall:             {rec:.4f}")
        print(f"  F1-Score:           {f1:.4f}")

        # Confusion matrix
        cm = confusion_matrix(y_val, y_pred)
        print(f"  Confusion Matrix:")
        print(f"    TN={cm[0][0]}  FP={cm[0][1]}")
        print(f"    FN={cm[1][0]}  TP={cm[1][1]}")

        if acc > best_accuracy:
            best_accuracy = acc
            best_model = model
            best_model_name = name

    print(f"\n{'='*60}")
    print(f"★ Best Model: {best_model_name} (Accuracy: {best_accuracy:.4f})")
    print(f"{'='*60}")

    # Re-train best model on the FULL training data for final predictions
    best_model.fit(X_train, y_train)
    print(f"✓ Re-trained {best_model_name} on full training data")

    # Feature importance (for tree-based models)
    if hasattr(best_model, "feature_importances_"):
        print(f"\n  Feature Importances ({best_model_name}):")
        importances = best_model.feature_importances_
        return best_model, best_model_name, importances

    return best_model, best_model_name, None


# ──────────────────────────────────────────────────────────────
# 5. Make Predictions on Test Data
# ──────────────────────────────────────────────────────────────
def make_predictions(model, X_test, test_ids, model_name):
    """Generate predictions for the test set."""
    print("\n" + "=" * 60)
    print("MAKING PREDICTIONS ON TEST DATA")
    print("=" * 60)

    y_pred = model.predict(X_test)
    y_pred_labels = np.where(y_pred == 1, "Y", "N")

    predictions_df = pd.DataFrame(
        {"Loan_ID": test_ids, "Loan_Status": y_pred_labels}
    )

    approved = (y_pred_labels == "Y").sum()
    rejected = (y_pred_labels == "N").sum()
    print(f"  Using model: {model_name}")
    print(f"  Total predictions:   {len(y_pred_labels)}")
    print(f"  Approved (Y):        {approved}")
    print(f"  Rejected (N):        {rejected}")

    return predictions_df


# ──────────────────────────────────────────────────────────────
# 6. Save Predictions
# ──────────────────────────────────────────────────────────────
def save_predictions(predictions_df, output_file="predictions.csv"):
    """Save prediction results to CSV."""
    predictions_df.to_csv(output_file, index=False)
    print(f"\n✓ Predictions saved to {output_file}")


# ──────────────────────────────────────────────────────────────
# Main Execution
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n")
    print("█" * 60)
    print("█  AI LAB 04 - LOAN APPROVAL PREDICTION SYSTEM")
    print("█  Approach: Machine Learning (scikit-learn)")
    print("█" * 60)

    # Step 1: Load data
    print("\nLoading data...")
    train_df, test_df = load_data(
        "train_u6lujuX_CVtuZ9i.csv", "test_Y3wMUE5_7gLdaTN.csv"
    )
    print(f"✓ Training data: {train_df.shape}")
    print(f"✓ Test data:     {test_df.shape}")

    # Step 2: EDA
    exploratory_data_analysis(train_df)

    # Step 3: Preprocessing
    X_train, y_train, X_test, feature_names, test_ids = preprocess_data(
        train_df.copy(), test_df.copy()
    )

    # Step 4: Train & evaluate models
    best_model, best_model_name, importances = train_and_evaluate(X_train, y_train)

    # Display feature importances if available
    if importances is not None:
        feat_imp = sorted(
            zip(feature_names, importances), key=lambda x: x[1], reverse=True
        )
        for fname, imp in feat_imp:
            print(f"    {fname:25s} → {imp:.4f}")

    # Step 5: Predictions
    predictions_df = make_predictions(best_model, X_test, test_ids, best_model_name)

    # Step 6: Save
    save_predictions(predictions_df)

    print("\n" + "█" * 60)
    print("█  LAB COMPLETED SUCCESSFULLY")
    print("█" * 60 + "\n")
