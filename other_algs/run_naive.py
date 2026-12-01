import sys
import os
sys.path.append(os.path.abspath("."))       # In order to see 'lord_proxy'

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import label_binarize
from sklearn.impute import SimpleImputer

import time, glob
from datetime import datetime

from lord_proxy import utilities
import mixed_naive_bayes as bayes


def run_cross_validate(data_path, base_dir, cv_folds=10):
    print(f'Data file path: {data_path}')
    
    random_state = 42
    data = pd.read_csv(data_path)

    # Split features and target
    target_column = data.columns[-1]
    X = data.drop(columns=[target_column])
    num_cols, bin_cols, cat_cols = bayes.split_feature_types(X)
    
    if len(num_cols) > 0:
        X_num = X[num_cols]
    else:
        X_num = None

    if len(bin_cols) > 0:
        X_bin = X[bin_cols]
    else:
        X_bin = None

    if len(cat_cols) > 0:
        X_cat = X[cat_cols]
    else:
        X_cat = None

    y = data[target_column]

    # Create KFold object
    kf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    # for result
    accuracies = []
    f1s = []
    aucs = []
    runtimes = []
    results = {"runtimes": runtimes, 
               "accuracies": accuracies,
               "f1s": f1s,
               "aucs": aucs}
    
    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X, y), start=1):
        if X_num is None:
            X_train_num, X_test_num = None, None
        else:
            X_train_num, X_test_num = X_num.iloc[train_idx], X_num.iloc[test_idx]
            col_means = X_train_num.mean()
            X_train_num = X_train_num.fillna(col_means)
            X_test_num = X_test_num.fillna(col_means)

        if X_bin is None:
            X_train_bin, X_test_bin = None, None
        else:
            X_train_bin, X_test_bin = X_bin.iloc[train_idx], X_bin.iloc[test_idx]
            imputer = SimpleImputer(strategy="most_frequent")
            X_train_bin = imputer.fit_transform(X_train_bin)
            X_test_bin = imputer.transform(X_test_bin)

        if X_cat is None:
            X_train_cat, X_test_cat = None, None
        else:
            X_cat = X_cat.fillna("__missing__")
            X_train_cat, X_test_cat = X_cat.iloc[train_idx], X_cat.iloc[test_idx]
            X_train_cat, enc = bayes.encode_cat_features(X_train_cat)
            X_test_cat = enc.transform(X_test_cat)
            X_train_cat = X_train_cat + 1
            X_test_cat = X_test_cat + 1

        y_train, y_test = y[train_idx], y[test_idx]
        print(f"Fold {fold_idx}")
        print("y_train length:", len(y_train), "y_test length:", len(y_test))

        start = time.perf_counter()
        model = bayes.MixedNaiveBayes()
        model.fit(X_train_num, X_train_bin, X_train_cat , y_train)
        y_pred, y_pred_prob = model.predict(X_test_num, X_test_bin, X_test_cat, return_prob=True)
        end = time.perf_counter()

        acc = accuracy_score(y_test.tolist(), y_pred)
        f1 = f1_score(y_test.tolist(), y_pred, average="macro")

        classes = model.classes_
        if len(classes) == 2:
            auc = roc_auc_score(y_test, y_pred_prob[:, 1])
        else:
            # manually encode y_test to one-hot, one-vs-rest is applied with this encode
            y_test_bin = label_binarize(y_test, classes=classes)        
            # only classes in test set are calculated for the auc value, macro average is derived from these classes.
            valid_classes = np.where(y_test_bin.sum(axis=0) > 0)[0]
            auc = roc_auc_score(
                    y_test_bin[:, valid_classes],
                    y_pred_prob[:, valid_classes],
                    average='macro'
                )

        accuracies.append(acc)
        f1s.append(f1)
        aucs.append(auc)
        runtimes.append(end-start)

    utilities.store_result(os.path.join(base_dir, "results.txt"), results)


######################
# data_paths = glob.glob("data/synthetic/*.csv", recursive=False)
data_paths = glob.glob("data/real/*.csv", recursive=False)
# data_paths = ["data/synthetic/005.csv"]
# data_paths = ["data/real/soybean.csv"]

exp_dir = os.path.join("outputs/other_algs/naive", datetime.now().strftime("%Y_%m_%d-%H_%M_%S"))
for data_path in data_paths:
    filename = os.path.basename(data_path)
    file_name_no_ext = os.path.splitext(filename)[0]
    base_dir = os.path.join(exp_dir, file_name_no_ext)
    os.makedirs(base_dir, exist_ok=True)
    run_cross_validate(data_path, base_dir=base_dir)
