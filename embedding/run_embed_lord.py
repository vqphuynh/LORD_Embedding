import sys
import os
sys.path.append(os.path.abspath("."))       # In order to see 'lord_proxy'

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score

import time, glob
from datetime import datetime

from lord_proxy import lord, utilities
import utils
from embedding import LordRuleEmbedding, generate_lordrule_embed


def run_cross_validate(data_path, base_dir, cv_folds=10):
    data = pd.read_csv(data_path, dtype='string')   #  Java LORD needs all data as string

    # Split features and target
    target_column = data.columns[-1]
    X = data.drop(columns=[target_column])
    y = data[target_column]

    # Create KFold object
    kf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

    # for LORD
    lord_accuracies = []
    lord_f1s = []
    lord_runtimes = []
    rule_lengths = []
    rule_counts = []
    lord_results = {"rule_lengths": rule_lengths, 
                    "rule_counts": rule_counts, 
                    "runtimes": lord_runtimes, 
                    "accuracies": lord_accuracies,
                    "f1s": lord_f1s}
    
    # for LORD embedding
    embed_accuracies = []
    embed_f1s = []
    embed_runtimes = []
    embed_rule_lengths = []
    embed_rule_counts = []
    embed_results = {"rule_lengths": embed_rule_lengths,
                     "rule_counts": embed_rule_counts,
                     "runtimes": embed_runtimes, 
                     "accuracies": embed_accuracies,
                     "f1s": embed_f1s}
    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X, y), start=1):
        output_dir = os.path.join(base_dir, f'fold{fold_idx:02d}')
        os.makedirs(output_dir, exist_ok=True)

        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        print(f"Fold {fold_idx}")
        print("X_train shape:", X_train.shape, "X_test shape:", X_test.shape)
        print("y_train length:", len(y_train), "y_test length:", len(y_test))
        
        start = time.perf_counter()
        model = lord.LocalRuleClassifier_OneHotExporter()
        model.fit(X_train, y_train, file_chanel=False)
        y_pred = model.predict(X_test)
        end = time.perf_counter()
        acc = accuracy_score(y_test.tolist(), y_pred)
        f1 = f1_score(y_test.tolist(), y_pred, average="macro")
        lord_accuracies.append(acc)
        lord_f1s.append(f1)
        lord_runtimes.append(end-start)
        rule_counts.append(model.get_rule_count())
        rule_lengths.append(model.get_avg_rule_length())
        
        model.export_onehot(output_dir, y_test.tolist())

        # apply LORD on the embedding
        start = time.perf_counter()
        embed_acc, embed_f1, rule_count, rule_length = run_lord( os.path.join(output_dir, "rules_onehot.csv"),
                                                        os.path.join(output_dir, "train_onehot.csv"),
                                                        os.path.join(output_dir, "test_onehot.csv"))
        end = time.perf_counter()
        embed_accuracies.append(embed_acc)
        embed_f1s.append(embed_f1)
        embed_runtimes.append(end-start)
        embed_rule_counts.append(rule_count)
        embed_rule_lengths.append(rule_length)
        
        utils.remove_files(output_dir, ["csv", "txt"])

    utilities.store_result(os.path.join(base_dir, "results_lord.txt"), lord_results)
    utilities.store_result(os.path.join(base_dir, "results_embed.txt"), embed_results)


def run_lord(rule_path: str, train_path: str, test_path: str):
    # Load embedding dataset
    embed_converter = LordRuleEmbedding(rule_path, embed_type='binary')
    X_train, y_train = generate_lordrule_embed(embed_converter, train_path)
    X_test, y_test = generate_lordrule_embed(embed_converter, test_path)

    col_names = [f"r{i+1}" for i in range(X_train.shape[1])]

    model = lord.LocalRuleClassifier()
    model.fit(pd.DataFrame(X_train, columns=col_names), 
              pd.Series(y_train.squeeze(), name="class"),
              all_nominal=True, file_chanel=False)

    y_pred = model.predict(pd.DataFrame(X_test, columns=col_names))

    acc = accuracy_score(y_test.squeeze(), np.array(y_pred).astype(int))
    f1 = f1_score(y_test.squeeze(), np.array(y_pred).astype(int), average="macro")
    return acc, f1, model.get_rule_count(), model.get_avg_rule_length()



######################
lord.start()

data_paths = glob.glob("data/real/*.csv", recursive=False)
# data_paths = glob.glob("data/synthetic/*.csv", recursive=False)
# data_paths = ["data/synthetic/005.csv"]

exp_dir = os.path.join("outputs/embedding/lord", datetime.now().strftime("%Y_%m_%d-%H_%M_%S"))
for data_path in data_paths:
    filename = os.path.basename(data_path)
    file_name_no_ext = os.path.splitext(filename)[0]
    base_dir = os.path.join(exp_dir, file_name_no_ext)
    os.makedirs(base_dir, exist_ok=True)
    run_cross_validate(data_path, base_dir=base_dir)
