import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from xgboost import XGBClassifier

GLOBAL_SEED = 42
DATA_FILE = "mushroom.csv"
TARGET = "poisonous"
FIXED_N_ESTIMATORS = 10
#Optimal values found by the R script (update these based on the R output)
OPTIMAL_DEPTH = 8
OPTIMAL_LEARN = 0.03901

#Odor has been removed to improve the challenge for the model
FEATURES = [
    "cap-shape",
    "cap-surface",
    "cap-color",
    "bruises",
    #"odor",
    "gill-attachment",
    "gill-spacing",
    "gill-size",
    "gill-color",
    "stalk-shape",
    "stalk-root",
    "stalk-surface-above-ring",
    "stalk-surface-below-ring",
    "stalk-color-above-ring",
    "stalk-color-below-ring",
    "veil-type",
    "veil-color",
    "ring-number",
    "ring-type",
    "spore-print-color",
    "population",
    "habitat",
]

#Get the data ready for the models to run on it
def load_and_split_data():
    data = pd.read_csv(DATA_FILE, header=0)

    X = data[FEATURES].copy()
    for col in X.columns:
        X[col] = X[col].astype("category")
    y = data[TARGET].map({"e": 0, "p": 1})

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=GLOBAL_SEED,
        stratify=y,
    )

    print("GLOBAL_SEED:", GLOBAL_SEED)
    print("X shape:", X.shape)
    print("Class counts:", y.value_counts().sort_index().to_dict())
    print("Training size:", len(X_train), "Testing size:", len(X_test))

    return X_train, X_test, y_train, y_test

#Create a model with given parameters
def build_model(depth, learn):
    return XGBClassifier(
        n_estimators=FIXED_N_ESTIMATORS,
        max_depth=depth,
        learning_rate=learn,
        enable_categorical=True,
        tree_method="hist",
        objective="binary:logistic",
        random_state=GLOBAL_SEED,
    )

#Evaluates a given model and gets the performance metrics
#Also uses cross validation to make the results more reliable
def evaluate_cv(model, X_train, y_train, cv):
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
    }

    cv_results = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        return_train_score=True,
        n_jobs=1,
    )

    train_acc = np.mean(cv_results["train_accuracy"])
    val_acc = np.mean(cv_results["test_accuracy"])

    return {
        "train_accuracy": train_acc,
        "test_accuracy": val_acc,
        "gap": train_acc - val_acc,
        "precision": np.mean(cv_results["test_precision"]),
        "recall": np.mean(cv_results["test_recall"]),
        "f1": np.mean(cv_results["test_f1"]),
    }

def print_result(result):
    print(
        f"train={result['train_accuracy']:.3f} "
        f"cv_val={result['test_accuracy']:.3f} gap={result['gap']:.3f} "
        f"precision={result['precision']:.3f} recall={result['recall']:.3f} "
        f"f1={result['f1']:.3f}"
    )

#Called to run a model at a given max_depth and learning_rate
def run_model(X_train, y_train, cv, depth, learn):
    xgbmodel = build_model(depth, learn)
    print("max_depth:", depth, "learning_rate:", learn)

    res = evaluate_cv(xgbmodel, X_train, y_train, cv)
    print_result(res)

    return {"max_depth": depth, "learning_rate": learn, **res}

#Test the optimal max_depth and learning_rate parameters from the R script
def verify_final_model(X_train, X_test, y_train, y_test, depth, learn):
    final_model = build_model(depth, learn)
    final_model.fit(X_train, y_train)
    
    preds = final_model.predict(X_test)
    print(f"Held-out Test F1: {f1_score(y_test, preds):.5f}")
    print(classification_report(y_test, preds, digits=4))
    
    return final_model

def main():
    X_train, X_test, y_train, y_test = load_and_split_data()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=GLOBAL_SEED)
    
    #Loop to run every combination of parameter settings and store results
    results = []
    for depth in [3, 4, 5, 6, 7, 8, 9]:
        for learn in [0.025, 0.05, 0.1, 0.2, 0.4]:
            row = run_model(X_train, y_train, cv, depth, learn)
            results.append(row)

    #Save the results to a .csv for the R script
    results_df = pd.DataFrame(results)
    results_df.to_csv("modeloutputs.csv", index=False)
    print(f"\nSaved {len(results_df)} runs to modeloutputs.csv")

    #Final check on optimal values made in the R script
    print("\nFinal Optimal Values Check:")
    final_model = verify_final_model(X_train, X_test, y_train, y_test, depth=OPTIMAL_DEPTH, learn=OPTIMAL_LEARN)
    
    #Create the importance graph using the optimal model
    importances = final_model.feature_importances_
    order = np.argsort(importances)
    plt.figure(figsize=(8, 5))
    plt.barh(np.array(FEATURES)[order], importances[order])
    plt.xlabel("Importance")
    plt.title(f"Feature Importance (depth={OPTIMAL_DEPTH}, lr={OPTIMAL_LEARN})")
    plt.tight_layout()
    plt.savefig("Optimal_Feature_Importance.png", dpi=180)
    plt.close()
    
if __name__ == "__main__":
    main()
