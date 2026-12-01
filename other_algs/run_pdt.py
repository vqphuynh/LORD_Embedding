import sys
import os
sys.path.append(os.path.abspath("."))       # In order to see 'lord_proxy'

import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
from sklearn.tree import DecisionTreeClassifier

import time, glob
from datetime import datetime

from lord_proxy import utilities


def run_cross_validate(data_path, base_dir, cv_folds=10):
    print(f'Data file path: {data_path}')
    
    random_state = 42
    data = pd.read_csv(data_path)

    # Split features and target
    target_column = data.columns[-1]
    X = data.drop(columns=[target_column])
    y = data[target_column]

    X = pd.get_dummies(X, dtype=int)   # convert categorical features to one-hot encoding, keep numerical features as the original

    # Create KFold object
    kf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    # for result
    accuracies = []
    f1s = []
    runtimes = []
    results = {"runtimes": runtimes, 
               "accuracies": accuracies,
               "f1s": f1s}
    
    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X, y), start=1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        print(f"Fold {fold_idx}")
        print("X_train shape:", X_train.shape, "X_test shape:", X_test.shape)
        print("y_train length:", len(y_train), "y_test length:", len(y_test))

        
        start = time.perf_counter()
        model = DecisionTreeClassifier(random_state=random_state)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        end = time.perf_counter()

        acc = accuracy_score(y_test.tolist(), y_pred)
        f1 = f1_score(y_test.tolist(), y_pred, average="macro")
        accuracies.append(acc)
        f1s.append(f1)
        runtimes.append(end-start)

    utilities.store_result(os.path.join(base_dir, "results.txt"), results)


######################
# data_paths = glob.glob("data/synthetic/*.csv", recursive=False)
data_paths = glob.glob("data/real/*.csv", recursive=False)
# data_paths = ["data/synthetic/005.csv"]
# data_paths = ["data/real/anneal.csv"]

exp_dir = os.path.join("outputs/other_algs/pdt", datetime.now().strftime("%Y_%m_%d-%H_%M_%S"))
for data_path in data_paths:
    filename = os.path.basename(data_path)
    file_name_no_ext = os.path.splitext(filename)[0]
    base_dir = os.path.join(exp_dir, file_name_no_ext)
    os.makedirs(base_dir, exist_ok=True)
    run_cross_validate(data_path, base_dir=base_dir)
