import numpy as np

from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import LabelBinarizer

from sklearn.metrics import (
    classification_report,
    roc_auc_score,
)

from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

from visualization import plot_decision_tree


# ------------------------------------------
# Prepare Dataset
# ------------------------------------------

def prepare_data(data):

    X = data.drop("NObeyesdad", axis=1)
    y = data["NObeyesdad"]

    return X, y


# ------------------------------------------
# Evaluate Model
# ------------------------------------------

def evaluate_model(model, X, y, model_name):

    print("=" * 60)
    print(model_name)
    print("=" * 60)

    kf = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    scores = cross_val_score(
        model,
        X,
        y,
        cv=kf,
        scoring="accuracy",
    )

    print(f"Cross Validation Accuracy : {scores.mean():.4f}")

    model.fit(X, y)

    predictions = model.predict(X)

    print("\nClassification Report\n")

    print(
        classification_report(
            y,
            predictions,
        )
    )

    if hasattr(model, "predict_proba"):

        lb = LabelBinarizer()

        y_bin = lb.fit_transform(y)

        probabilities = model.predict_proba(X)

        auc_scores = []

        for i in range(y_bin.shape[1]):

            auc = roc_auc_score(
                y_bin[:, i],
                probabilities[:, i],
            )

            auc_scores.append(auc)

        print(
            f"\nAverage ROC-AUC : {np.mean(auc_scores):.4f}"
        )

    return model


# ------------------------------------------
# SVM
# ------------------------------------------

def svm_classifier(X, y):

    model = SVC(
        kernel="rbf",
        probability=True,
        random_state=42,
    )

    evaluate_model(
        model,
        X,
        y,
        "Support Vector Machine",
    )


# ------------------------------------------
# Decision Tree
# ------------------------------------------

def decision_tree_classifier(X, y):

    model = DecisionTreeClassifier(
        max_depth=5,
        min_samples_split=10,
        random_state=42,
    )

    model = evaluate_model(
        model,
        X,
        y,
        "Decision Tree",
    )

    plot_decision_tree(
        model,
        X.columns,
    )


# ------------------------------------------
# Naive Bayes
# ------------------------------------------

def naive_bayes_classifier(X, y):

    model = GaussianNB()

    evaluate_model(
        model,
        X,
        y,
        "Naive Bayes",
    )


# ------------------------------------------
# KNN
# ------------------------------------------

def knn_classifier(X, y):

    for k in [1, 3]:

        model = KNeighborsClassifier(
            n_neighbors=k,
        )

        evaluate_model(
            model,
            X,
            y,
            f"KNN (K={k})",
        )


# ------------------------------------------
# Random Forest
# ------------------------------------------

def random_forest_classifier(X, y):

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        min_samples_split=10,
        random_state=42,
    )

    evaluate_model(
        model,
        X,
        y,
        "Random Forest",
    )


# ------------------------------------------
# Run All Models
# ------------------------------------------

def run_classification(data):

    print("\n")
    print("=" * 60)
    print("Classification Models")
    print("=" * 60)

    X, y = prepare_data(data)

    svm_classifier(X, y)

    decision_tree_classifier(X, y)

    naive_bayes_classifier(X, y)

    knn_classifier(X, y)

    random_forest_classifier(X, y)