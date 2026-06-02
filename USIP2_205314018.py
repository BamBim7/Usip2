
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    GridSearchCV
)

from sklearn.preprocessing import (
    LabelEncoder,
    StandardScaler,
    label_binarize
)

from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier


df = pd.read_csv("Maternal Health Risk Data Set.csv")

print("\n===== DATASET =====")
print(df.head())

print("\n===== INFO DATA =====")
print(df.info())

print("\n===== STATISTIK DATA =====")
print(df.describe())


encoder = LabelEncoder()
df["RiskLevel"] = encoder.fit_transform(df["RiskLevel"])

print("\nLabel Risk:")
for i, label in enumerate(encoder.classes_):
    print(i, "=", label)


X = df.drop("RiskLevel", axis=1)
y = df["RiskLevel"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

print("\nJumlah Training :", len(X_train))
print("Jumlah Testing  :", len(X_test))

#
models = {
    "Random Forest":
        RandomForestClassifier(random_state=42),

    "SVM":
        SVC(probability=True, random_state=42),

    "KNN":
        KNeighborsClassifier(),

    "Naive Bayes":
        GaussianNB(),

    "ANN":
        MLPClassifier(
            hidden_layer_sizes=(100,),
            max_iter=1000,
            random_state=42
        ),

    "Decision Tree":
        DecisionTreeClassifier(random_state=42)
}


hasil = []

for name, model in models.items():

    print("\n" + "="*60)
    print("MODEL :", name)

    if name in ["SVM", "KNN", "ANN"]:

        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", model)
        ])

    else:
        pipeline = model

    cv_score = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=5,
        scoring="accuracy"
    )

    
    pipeline.fit(X_train, y_train)

    
    y_pred = pipeline.predict(X_test)

    
    acc = accuracy_score(y_test, y_pred)

    
    y_prob = pipeline.predict_proba(X_test)

    y_test_bin = label_binarize(
        y_test,
        classes=np.unique(y)
    )

    auc = roc_auc_score(
        y_test_bin,
        y_prob,
        multi_class="ovr"
    )

    hasil.append([
        name,
        cv_score.mean(),
        acc,
        auc
    ])

    print("Cross Validation :", round(cv_score.mean(),4))
    print("Testing Accuracy :", round(acc,4))
    print("ROC-AUC          :", round(auc,4))

    print("\nClassification Report")
    print(classification_report(y_test, y_pred))

    print("Confusion Matrix")
    print(confusion_matrix(y_test, y_pred))

# =====================================================

hasil_df = pd.DataFrame(
    hasil,
    columns=[
        "Model",
        "CV Accuracy",
        "Testing Accuracy",
        "ROC-AUC"
    ]
)

print("\n===== PERBANDINGAN MODEL =====")
print(hasil_df)

##
plt.figure(figsize=(10,5))

plt.bar(
    hasil_df["Model"],
    hasil_df["Testing Accuracy"]
)

plt.title("Perbandingan Accuracy Model")
plt.ylabel("Accuracy")
plt.xticks(rotation=20)

plt.tight_layout()
plt.show()

# =====================================================
# HYPERPARAMETER TUNING
# RANDOM FOREST
# =====================================================

print("\n===== GRID SEARCH RANDOM FOREST =====")

params = {
    "n_estimators": [50,100,200],
    "max_depth": [5,10,15,None]
}

grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid=params,
    cv=5,
    scoring="accuracy"
)

grid.fit(X_train, y_train)

print("Best Parameter :", grid.best_params_)
print("Best Score     :", round(grid.best_score_,4))

best_model = grid.best_estimator_

y_pred_best = best_model.predict(X_test)

print("\nAccuracy RF Tuned :",
      accuracy_score(y_test, y_pred_best))

print("\nClassification Report RF Tuned")
print(classification_report(y_test, y_pred_best))