from pathlib import Path
import json
import joblib
import sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import recall_score, precision_score, roc_auc_score

ARTIFACT_DIR = Path("app/artifacts")
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

bundle = load_breast_cancer(as_frame=True)
X = bundle.data
y = bundle.target

print("Shape:", X.shape)
print("Label counts:", y.value_counts().to_dict())
print("Target names:", bundle.target_names)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("svc", SVC(kernel="rbf", probability=True,
                class_weight="balanced", random_state=42))
])
param_grid = {
    "svc__C": [0.1, 1, 10, 100],
    "svc__gamma": ["scale", 0.001, 0.01, 0.1],
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
search = GridSearchCV(
    estimator=pipeline, param_grid=param_grid,
    scoring="recall_macro", cv=cv, n_jobs=-1, refit=True
)
search.fit(X_train, y_train)
model = search.best_estimator_

print("Best params:", search.best_params_)

pred = model.predict(X_test)
proba = model.predict_proba(X_test)[:, 0]
print("Sensitivity (malignant):", recall_score(y_test, pred, pos_label=0))
print("Precision (malignant):", precision_score(y_test, pred, pos_label=0))
print("ROC-AUC:", roc_auc_score((y_test == 0).astype(int), proba))

model_path = ARTIFACT_DIR / "breast_cancer_svm.joblib"
joblib.dump(model, model_path)
print(f"Saved model -> {model_path} ({model_path.stat().st_size} bytes)")

metadata = {
    "model_name": "breast-cancer-svm-rbf",
    "model_version": "1.0.0",
    "feature_names": list(X.columns),
    "class_mapping": {"0": "malignant", "1": "benign"},
    "best_params": search.best_params_,
    "sklearn_version": sklearn.__version__,
    "warning": "Educational use only; not a medical diagnosis.",
}
meta_path = ARTIFACT_DIR / "metadata.json"
meta_path.write_text(
    json.dumps(metadata, ensure_ascii=False, indent=2),
    encoding="utf-8"
)
print(f"Saved metadata -> {meta_path} ({meta_path.stat().st_size} bytes)")