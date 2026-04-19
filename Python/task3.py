
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve, auc
from sklearn import tree
from sklearn.ensemble import RandomForestClassifier


df = pd.read_csv("Data/bank.csv", sep=";")

print("Shape:", df.shape)
print(df.head())


df = pd.get_dummies(df, drop_first=True)

if "y_yes" not in df.columns:
    raise ValueError("Target column 'y_yes' not found after encoding")

X = df.drop("y_yes", axis=1)
y = df["y_yes"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

dt_model = DecisionTreeClassifier(
    criterion='entropy',
    max_depth=6,
    min_samples_split=20,
    min_samples_leaf=10,
    random_state=42
)

dt_model.fit(X_train, y_train)
y_pred = dt_model.predict(X_test)

# ==========================================
# 7. Decision Tree Evaluation
# ==========================================
print("\n🌳 Decision Tree Results")
print("Accuracy:", accuracy_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

# ==========================================
# 8. Random Forest Model
# ==========================================
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=8,
    min_samples_split=20,
    min_samples_leaf=10,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

# ==========================================
# 9. Random Forest Evaluation
# ==========================================
print("\n🌲 Random Forest Results")
print("Accuracy:", accuracy_score(y_test, rf_pred))
print(confusion_matrix(y_test, rf_pred))
print(classification_report(y_test, rf_pred))

# ==========================================
# 10. Model Comparison
# ==========================================
print("\n📊 Model Comparison")
print("Decision Tree:", accuracy_score(y_test, y_pred))
print("Random Forest:", accuracy_score(y_test, rf_pred))

# ==========================================
# 11. Feature Importance (Random Forest)
# ==========================================
importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1][:10]

plt.figure(figsize=(10,6))
plt.title("Top 10 Feature Importances (Random Forest)")
plt.bar(range(len(indices)), importances[indices])
plt.xticks(range(len(indices)), X.columns[indices], rotation=45)
plt.tight_layout()
plt.show()

# ==========================================
# 12. ROC Curve
# ==========================================

# Random Forest ROC
rf_probs = rf_model.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, rf_probs)
roc_auc = auc(fpr, tpr)

# Decision Tree ROC
dt_probs = dt_model.predict_proba(X_test)[:, 1]
fpr_dt, tpr_dt, _ = roc_curve(y_test, dt_probs)
auc_dt = auc(fpr_dt, tpr_dt)

# Plot
plt.figure(figsize=(8,6))
plt.plot(fpr_dt, tpr_dt, label=f"Decision Tree (AUC = {auc_dt:.2f})")
plt.plot(fpr, tpr, label=f"Random Forest (AUC = {roc_auc:.2f})")
plt.plot([0,1], [0,1], linestyle='--')

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.grid()
plt.show()

# ==========================================
# 13. Decision Tree Visualization (Optional)
# ==========================================
plt.figure(figsize=(20,10))
tree.plot_tree(
    dt_model,
    feature_names=X.columns,
    class_names=["No", "Yes"],
    filled=True
)
plt.title("Decision Tree")
plt.show()