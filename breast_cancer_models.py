import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# ========== 1) Load and Prepare Data ==========
cancer_data = load_breast_cancer()
features = pd.DataFrame(cancer_data.data, columns=cancer_data.feature_names)
labels = cancer_data.target

# Split into training and testing sets (70% train, 30% test)
X_train, X_test, y_train, y_test = train_test_split(
    features, labels, test_size=0.3, stratify=labels, random_state=42
)

# ========== 2) Initialize Models ==========
model_list = [
    ("Decision Tree", DecisionTreeClassifier(random_state=42)),
    ("Random Forest", RandomForestClassifier(n_estimators=100, random_state=42)),
    ("Gradient Boosting", GradientBoostingClassifier(random_state=42))
]

# ========== 3) Train and Evaluate ==========
for model_name, clf in model_list:
    clf.fit(X_train, y_train)
    train_accuracy = clf.score(X_train, y_train)
    test_accuracy  = clf.score(X_test, y_test)

    print("\n------------------------------")
    print(f"Model: {model_name}")
    print("------------------------------")
    print(f"Training Accuracy: {train_accuracy:.4f}")
    print(f"Testing  Accuracy: {test_accuracy:.4f}")

    # Display top 5 features if model supports feature importance
    if hasattr(clf, "feature_importances_"):
        feat_importance = pd.Series(clf.feature_importances_, index=features.columns)
        top_features = feat_importance.sort_values(ascending=False).head(5)
        print("\nTop 5 Features by Importance:")
        print(top_features)
