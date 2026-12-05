"""
Simple Explainable AI (XAI) example with SHAP

Task  : Predict breast cancer (malignant vs benign) from 30 clinical features
Model : Random Forest
XAI   : SHAP (SHapley Additive exPlanations)

Install: pip install shap scikit-learn matplotlib
"""
import matplotlib
matplotlib.use("Agg")            # Save figures to files (no pop-up window)
import matplotlib.pyplot as plt
import shap
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# ============================================================
# 1. Load data
# ============================================================
data = load_breast_cancer(as_frame=True)
X = data.data                    # 569 patients x 30 features (DataFrame)
y = data.target                  # 0 = malignant, 1 = benign

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ============================================================
# 2. Train a model
# ============================================================
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)
print(f"Test accuracy: {model.score(X_test, y_test):.3f}")

# ============================================================
# 3. Compute SHAP values
# ============================================================
explainer = shap.TreeExplainer(model)     # Fast, exact explainer for tree models
shap_values = explainer(X_test)           # shape: (patients, features, classes)

# Keep only the explanation for class 1 (= benign)
sv = shap_values[:, :, 1]

# ============================================================
# 4. Global explanation: which features matter most overall?
# ============================================================
# 4-1) Bar plot: mean |SHAP value| per feature
shap.plots.bar(sv, max_display=10, show=False)
plt.title("Global feature importance (mean |SHAP|)")
plt.tight_layout()
plt.savefig("shap_bar.png", dpi=150)
plt.close()

# 4-2) Beeswarm plot: direction + size of each feature's effect
shap.plots.beeswarm(sv, max_display=10, show=False)
plt.title("How each feature pushes predictions")
plt.tight_layout()
plt.savefig("shap_beeswarm.png", dpi=150)
plt.close()

# ============================================================
# 5. Local explanation: why did the model decide THIS for one patient?
# ============================================================
patient = 0
shap.plots.waterfall(sv[patient], max_display=10, show=False)
plt.title(f"Explanation for test patient #{patient}")
plt.tight_layout()
plt.savefig("shap_waterfall_patient0.png", dpi=150)
plt.close()

prob = model.predict_proba(X_test.iloc[[patient]])[0, 1]
print(f"Patient #{patient}: predicted probability of benign = {prob:.3f}")
print(f"  base value (average prediction) = {sv.base_values[patient]:.3f}")
print(f"  base value + sum of SHAP values = {sv.base_values[patient] + sv.values[patient].sum():.3f}")

print("\nSaved: shap_bar.png, shap_beeswarm.png, shap_waterfall_patient0.png")
