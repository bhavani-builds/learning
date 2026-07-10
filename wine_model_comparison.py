# ============================================================
#  Best ML Model Comparison - Wine Dataset
#  Compares 5 Algorithms using Cross-Validation & Boxplot
# ============================================================

from sklearn.datasets import load_wine
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import numpy as np

# ─────────────────────────────────────────
# Load Dataset
# ─────────────────────────────────────────
wine = load_wine()
X = wine.data
y = wine.target

print("=" * 60)
print("     BEST ML MODEL COMPARISON - WINE DATASET")
print("=" * 60)
print(f"\n  Total Samples  : {X.shape[0]}")
print(f"  Total Features : {X.shape[1]}")
print(f"  Classes        : {list(wine.target_names)}")

# ─────────────────────────────────────────
# Define 5 Models
# ─────────────────────────────────────────
models = [
    ("KNN",                KNeighborsClassifier(n_neighbors=5)),
    ("Decision Tree",      DecisionTreeClassifier(random_state=42)),
    ("Random Forest",      RandomForestClassifier(n_estimators=100, random_state=42)),
    ("SVM",                SVC(kernel='rbf', random_state=42)),
    ("Logistic Regression",LogisticRegression(max_iter=10000, random_state=42)),
]

# ─────────────────────────────────────────
# Cross-Validation (10-Fold) for each model
# ─────────────────────────────────────────
print("\n[ Cross-Validation Results (10-Fold) ]")
print("-" * 60)
print(f"  {'Model':<22} {'Mean Accuracy':>14}  {'Std Dev':>8}")
print("-" * 60)

results = []
names   = []

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

for name, model in models:
    cv_scores = cross_val_score(model, X_scaled, y, cv=10, scoring='accuracy')
    results.append(cv_scores)
    names.append(name)
    print(f"  {name:<22} {cv_scores.mean()*100:>13.2f}%  {cv_scores.std()*100:>7.2f}%")

print("-" * 60)

# ─────────────────────────────────────────
# Boxplot Comparison
# ─────────────────────────────────────────
plt.figure(figsize=(10, 6))
plt.boxplot(results, labels=names, patch_artist=True,
            boxprops=dict(facecolor='lightblue', color='navy'),
            medianprops=dict(color='red', linewidth=2),
            whiskerprops=dict(color='navy'),
            capprops=dict(color='navy'),
            flierprops=dict(marker='o', color='gray', markersize=5))

plt.title('ML Model Comparison - Wine Dataset\n(10-Fold Cross Validation Accuracy)', fontsize=14, fontweight='bold')
plt.xlabel('Algorithm', fontsize=12)
plt.ylabel('Accuracy Score', fontsize=12)
plt.ylim([0.7, 1.05])
plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig('model_comparison_boxplot.png', dpi=150)
plt.show()
print("\n  Boxplot saved as 'model_comparison_boxplot.png'")

# ─────────────────────────────────────────
# Select Best Model
# ─────────────────────────────────────────
mean_scores = [r.mean() for r in results]
best_index  = np.argmax(mean_scores)
best_name   = names[best_index]
best_score  = mean_scores[best_index]

print(f"\n[ Best Model Selected ]")
print("-" * 60)
print(f"  Model    : {best_name}")
print(f"  Accuracy : {best_score * 100:.2f}%")

# ─────────────────────────────────────────
# Final Evaluation of Best Model
# ─────────────────────────────────────────
print(f"\n[ Final Evaluation of Best Model: {best_name} ]")
print("-" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

best_model = dict(models)[best_name]
best_model.fit(X_train, y_train)
y_pred = best_model.predict(X_test)

print(f"\n  Test Accuracy : {accuracy_score(y_test, y_pred) * 100:.2f}%")
print(f"\n  Classification Report:")
print(classification_report(y_test, y_pred, target_names=wine.target_names))

print("=" * 60)
print("  Done!")
print("=" * 60)
