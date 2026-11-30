import sys
import os
sys.path.append(os.path.abspath("."))       # In order to see 'lord_proxy'

import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import BernoulliNB, CategoricalNB
from sklearn.preprocessing import label_binarize

import time, glob
from datetime import datetime

import utils
from lord_proxy import lord, utilities
from embedding import LordRuleEmbedding, generate_lordrule_embed
from sklearn.metrics import roc_auc_score
import numpy as np


def run_cross_validate(data_path, base_dir, cv_folds=10, m=0.1):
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
    embed_aucs = []
    embed_runtimes = []
    embed_results = {"runtimes": embed_runtimes, 
                     "accuracies": embed_accuracies,
                     "f1s": embed_f1s,
                     "auc": embed_aucs}
    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X, y), start=1):
        output_dir = os.path.join(base_dir, f'fold{fold_idx:02d}')
        os.makedirs(output_dir, exist_ok=True)

        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        print(f"Fold {fold_idx}")
        print("X_train shape:", X_train.shape, "X_test shape:", X_test.shape)
        print("y_train length:", len(y_train), "y_test length:", len(y_test))
        
        start = time.perf_counter()
        model = lord.LocalRuleClassifier_OneHotExporter(metric="MESTIMATE", metric_arg=m)
        # model = lord.LocalRuleClassifierE_OneHotExporter(metric="MESTIMATE", metric_arg=m)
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

        # apply naive bayes on the embedding
        start = time.perf_counter()
        embed_acc, embed_f1, embed_auc = run_naive_bayes( os.path.join(output_dir, "rules_onehot.csv"),
                                                os.path.join(output_dir, "train_onehot.csv"),
                                                os.path.join(output_dir, "test_onehot.csv"),
                                                output_dir)
        end = time.perf_counter()
        embed_accuracies.append(embed_acc)
        embed_f1s.append(embed_f1)
        embed_aucs.append(embed_auc)
        embed_runtimes.append(end-start)
        
        utils.remove_files(output_dir, ["csv", "txt"])

    utilities.store_result(os.path.join(base_dir, "results_lord.txt"), lord_results)
    utilities.store_result(os.path.join(base_dir, "results_embed.txt"), embed_results)




def run_naive_bayes(rule_path: str, train_path: str, test_path: str, output_dir: str):
    # Load embedding dataset
    embed_converter = LordRuleEmbedding(rule_path, embed_type='binary')
    X_train, y_train = generate_lordrule_embed(embed_converter, train_path)     # X_train, y_train are numpy arrays
    X_test, y_test = generate_lordrule_embed(embed_converter, test_path)

    # store_dataset_to_csv(os.path.join(output_dir, "embedding_train.csv"), X_train, y_train)
    # store_dataset_to_csv(os.path.join(output_dir, "embedding_test.csv"), X_test, y_test)

    col_names = [f"r{i+1}" for i in range(X_train.shape[1])]

    model = BernoulliNB()
    # model = CategoricalNB()
    model.fit(pd.DataFrame(X_train, columns=col_names), 
              pd.Series(y_train.squeeze(), name="class"))

    y_pred = model.predict(pd.DataFrame(X_test, columns=col_names))
    y_test = y_test.squeeze()
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="macro")

    classes = model.classes_

    if len(classes) == 2:
        y_pred_prob = model.predict_proba(pd.DataFrame(X_test, columns=col_names))[:, 1]
        auc = roc_auc_score(y_test, y_pred_prob)
    else:
        # manually encode y_test to one-hot, one-vs-rest is applied with this encode
        y_test_bin = label_binarize(y_test, classes=classes) 
         # only classes in test set are calculated for the auc value, macro average is derived from these classes.       
        valid_classes = np.where(y_test_bin.sum(axis=0) > 0)[0]    
        y_pred_prob = model.predict_proba(pd.DataFrame(X_test, columns=col_names))
        auc = roc_auc_score(
                y_test_bin[:, valid_classes],
                y_pred_prob[:, valid_classes],
                average='macro'
            )

    return acc, f1, auc



def store_dataset_to_csv(output_path: str, X, y):
    n_rules = X.shape[1]
    df = pd.DataFrame(data=X, columns=[f'r{i}' for i in range(n_rules)])
    df["class"] = y
    df.to_csv(output_path, index=False)



######################
lord.start()

# data_paths = glob.glob("data/synthetic/*.csv", recursive=False)
data_paths = glob.glob("data/real/*.csv", recursive=False)
# data_paths = {"data/real/sick.csv", 
#               "data/real/soybean.csv"}
# exclude = ['adult.csv', "connect-4.csv", "bank.csv"]
# data_paths = [path for path in data_paths if os.path.basename(path) not in exclude]
m_values = [0.1, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 10, 15, 20, 25, 40, 50, 75, 100]

# import argparse
# parser = argparse.ArgumentParser(description="Provide: m-estimate argument")
# parser.add_argument("--m", type=float, default=0.1)
# args = parser.parse_args()

for m in m_values:
    exp_dir = os.path.join("outputs/embedding/naive", f'm{m}_{datetime.now().strftime("%Y_%m_%d-%H_%M_%S")}')
    for data_path in data_paths:
        filename = os.path.basename(data_path)
        file_name_no_ext = os.path.splitext(filename)[0]
        base_dir = os.path.join(exp_dir, file_name_no_ext)
        os.makedirs(base_dir, exist_ok=True)
        run_cross_validate(data_path, base_dir=base_dir, m=m)
