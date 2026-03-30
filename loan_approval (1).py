"""
Loan Approval Prediction - ML Project
======================================
Includes: Data preprocessing, ML model training, Prediction/approval logic

Install dependencies:
    pip install scikit-learn pandas numpy matplotlib seaborn
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score, roc_curve)

# ── 1. GENERATE SYNTHETIC DATASET ──────────────────────────────────────────

def generate_dataset(n_samples=1000, random_state=42):
    rng = np.random.default_rng(random_state)
    age              = rng.integers(21, 65, n_samples).astype(float)
    income           = rng.integers(20_000, 200_000, n_samples).astype(float)
    loan_amount      = rng.integers(5_000, 500_000, n_samples).astype(float)
    loan_term        = rng.choice([12, 24, 36, 48, 60], n_samples).astype(float)
    credit_score     = rng.integers(300, 850, n_samples).astype(float)
    employment_years = rng.integers(0, 30, n_samples).astype(float)
    num_dependents   = rng.integers(0, 5, n_samples).astype(float)
    existing_loans   = rng.integers(0, 4, n_samples).astype(float)
    education        = rng.choice(["High School", "Bachelor", "Master", "PhD"], n_samples)
    property_area    = rng.choice(["Urban", "Semiurban", "Rural"], n_samples)
    self_employed    = rng.choice(["Yes", "No"], n_samples)

    # Introduce ~3% missing values
    for arr in [credit_score, income, employment_years]:
        arr[rng.random(n_samples) < 0.03] = np.nan

    debt_to_income = loan_amount / (income + 1)
    approval_score = (
        (credit_score / 850) * 40
        + (1 - np.clip(debt_to_income, 0, 5) / 5) * 30
        + (employment_years / 30) * 20
        + (income / 200_000) * 10
    )
    loan_status = ((approval_score + rng.normal(0, 5, n_samples)) >= 55).astype(int)

    return pd.DataFrame({
        "Age": age, "Income": income, "LoanAmount": loan_amount,
        "LoanTerm": loan_term, "CreditScore": credit_score,
        "EmploymentYears": employment_years, "NumDependents": num_dependents,
        "ExistingLoans": existing_loans, "Education": education,
        "PropertyArea": property_area, "SelfEmployed": self_employed,
        "LoanStatus": loan_status,
    })

# ── 2. PREPROCESSING ────────────────────────────────────────────────────────

NUMERIC_FEATURES     = ["Age", "Income", "LoanAmount", "LoanTerm", "CreditScore",
                         "EmploymentYears", "NumDependents", "ExistingLoans"]
CATEGORICAL_FEATURES = ["Education", "PropertyArea", "SelfEmployed"]

class OrdinalEncoderWrapper:
    def fit(self, X, y=None):
        self.encoders_ = {}
        for i in range(X.shape[1]):
            le = LabelEncoder()
            le.fit(X[:, i].astype(str))
            self.encoders_[i] = le
        return self

    def transform(self, X):
        out = X.copy()
        for i, le in self.encoders_.items():
            out[:, i] = le.transform(X[:, i].astype(str))
        return out.astype(float)

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)

def build_preprocessor():
    num_pipe = Pipeline([("impute", SimpleImputer(strategy="median")),
                         ("scale",  StandardScaler())])
    cat_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                         ("encode", OrdinalEncoderWrapper())])
    return ColumnTransformer([
        ("num", num_pipe, NUMERIC_FEATURES),
        ("cat", cat_pipe, CATEGORICAL_FEATURES),
    ])

# ── 3. MODEL TRAINING ───────────────────────────────────────────────────────

def build_models(preprocessor):
    return {
        "Logistic Regression": Pipeline([
            ("prep", preprocessor),
            ("model", LogisticRegression(max_iter=1000, random_state=42))]),
        "Random Forest": Pipeline([
            ("prep", preprocessor),
            ("model", RandomForestClassifier(n_estimators=200, random_state=42))]),
        "Gradient Boosting": Pipeline([
            ("prep", preprocessor),
            ("model", GradientBoostingClassifier(n_estimators=200, random_state=42))]),
    }

def train_and_evaluate(models, X_train, X_test, y_train, y_test):
    results = {}
    for name, pipe in models.items():
        print(f"\n── {name} ──")
        pipe.fit(X_train, y_train)
        y_pred  = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]
        acc = accuracy_score(y_test, y_pred)
        roc = roc_auc_score(y_test, y_proba)
        cv  = cross_val_score(pipe, X_train, y_train, cv=5, scoring="accuracy").mean()
        print(f"  Accuracy: {acc:.4f} | ROC-AUC: {roc:.4f} | CV Accuracy: {cv:.4f}")
        print(classification_report(y_test, y_pred, target_names=["Rejected", "Approved"]))
        results[name] = {"pipeline": pipe, "accuracy": acc, "roc_auc": roc,
                         "y_pred": y_pred, "y_proba": y_proba}
    return results

# ── 4. VISUALIZATION ────────────────────────────────────────────────────────

def plot_results(results, y_test):
    n = len(results)
    fig, axes = plt.subplots(2, n, figsize=(7 * n, 11))
    fig.suptitle("Loan Approval – Model Evaluation", fontsize=15, fontweight="bold")

    for idx, (name, res) in enumerate(results.items()):
        cm = confusion_matrix(y_test, res["y_pred"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Rejected", "Approved"],
                    yticklabels=["Rejected", "Approved"], ax=axes[0, idx])
        axes[0, idx].set_title(f"{name}\nAcc: {res['accuracy']:.3f}")
        axes[0, idx].set_xlabel("Predicted")
        axes[0, idx].set_ylabel("Actual")

        fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
        axes[1, idx].plot(fpr, tpr, lw=2, label=f"AUC={res['roc_auc']:.3f}")
        axes[1, idx].plot([0, 1], [0, 1], "k--", lw=1)
        axes[1, idx].set_title(f"ROC – {name}")
        axes[1, idx].set_xlabel("False Positive Rate")
        axes[1, idx].set_ylabel("True Positive Rate")
        axes[1, idx].legend(loc="lower right")

    plt.tight_layout()
    plt.savefig("loan_approval_results.png", dpi=150, bbox_inches="tight")
    print("\nPlot saved → loan_approval_results.png")
    plt.show()

    # Feature importance – Random Forest
    rf  = results["Random Forest"]["pipeline"].named_steps["model"]
    imp = pd.DataFrame({"Feature": NUMERIC_FEATURES + CATEGORICAL_FEATURES,
                        "Importance": rf.feature_importances_}).sort_values("Importance")
    plt.figure(figsize=(8, 5))
    plt.barh(imp["Feature"], imp["Importance"], color="#378ADD")
    plt.title("Feature Importance – Random Forest", fontweight="bold")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150, bbox_inches="tight")
    print("Feature importance saved → feature_importance.png")
    plt.show()

# ── 5. PREDICTION / APPROVAL LOGIC ─────────────────────────────────────────

def predict_loan(pipeline, applicant: dict):
    """
    Predict loan approval for a single applicant.
    Returns dict with status, probability, risk level, and notes.
    """
    df_in    = pd.DataFrame([applicant])
    prob     = pipeline.predict_proba(df_in)[0][1]
    approved = pipeline.predict(df_in)[0]

    risk = "Low" if prob >= 0.75 else "Medium" if prob >= 0.50 else "High"

    flags = []
    if applicant.get("CreditScore", 700) < 600:
        flags.append("Credit score below 600 – high risk.")
    if applicant.get("Income", 1) > 0:
        dti = applicant["LoanAmount"] / applicant["Income"]
        if dti > 4:
            flags.append(f"High debt-to-income ratio ({dti:.1f}x annual income).")
    if applicant.get("ExistingLoans", 0) >= 3:
        flags.append("Multiple existing loans detected.")
    if applicant.get("EmploymentYears", 5) < 2:
        flags.append("Short employment history (< 2 years).")

    return {
        "status":      "APPROVED" if approved == 1 else "REJECTED",
        "probability": round(prob * 100, 2),
        "risk_level":  risk,
        "notes":       flags or ["No major risk factors identified."],
    }

def print_decision(result):
    icon = "✅" if result["status"] == "APPROVED" else "❌"
    print("\n" + "=" * 45)
    print("  LOAN APPROVAL DECISION")
    print("=" * 45)
    print(f"  Outcome     : {icon} {result['status']}")
    print(f"  Probability : {result['probability']}%")
    print(f"  Risk Level  : {result['risk_level']}")
    print("  Notes:")
    for note in result["notes"]:
        print(f"    • {note}")
    print("=" * 45)

# ── 6. MAIN ─────────────────────────────────────────────────────────────────

def main():
    print("=" * 50)
    print("  LOAN APPROVAL PREDICTION – ML PIPELINE")
    print("=" * 50)

    print("\n[1] Generating dataset...")
    df = generate_dataset(n_samples=1500)
    print(f"    Rows: {len(df)} | Approval rate: {df['LoanStatus'].mean()*100:.1f}%")

    X = df.drop(columns=["LoanStatus"])
    y = df["LoanStatus"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"\n[2] Train / Test split: {len(X_train)} / {len(X_test)}")

    print("\n[3] Training models...")
    preprocessor = build_preprocessor()
    models       = build_models(preprocessor)
    results      = train_and_evaluate(models, X_train, X_test, y_train, y_test)

    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    best_pipe = results[best_name]["pipeline"]
    print(f"\n[4] Best model: {best_name}  (AUC = {results[best_name]['roc_auc']:.4f})")

    print("\n[5] Generating plots...")
    plot_results(results, y_test)

    print("\n[6] Sample predictions:")
    applicants = [
        {   # Strong profile
            "Age": 35, "Income": 90_000, "LoanAmount": 120_000, "LoanTerm": 36,
            "CreditScore": 780, "EmploymentYears": 10, "NumDependents": 1,
            "ExistingLoans": 0, "Education": "Master",
            "PropertyArea": "Urban", "SelfEmployed": "No",
        },
        {   # Weak profile
            "Age": 24, "Income": 22_000, "LoanAmount": 300_000, "LoanTerm": 60,
            "CreditScore": 520, "EmploymentYears": 1, "NumDependents": 3,
            "ExistingLoans": 3, "Education": "High School",
            "PropertyArea": "Rural", "SelfEmployed": "Yes",
        },
        {   # Borderline profile
            "Age": 42, "Income": 55_000, "LoanAmount": 150_000, "LoanTerm": 48,
            "CreditScore": 650, "EmploymentYears": 5, "NumDependents": 2,
            "ExistingLoans": 1, "Education": "Bachelor",
            "PropertyArea": "Semiurban", "SelfEmployed": "No",
        },
    ]
    labels = ["Strong Applicant", "Weak Applicant", "Borderline Applicant"]
    for label, app in zip(labels, applicants):
        print(f"\n  >>> {label}")
        print_decision(predict_loan(best_pipe, app))


if __name__ == "__main__":
    main()
