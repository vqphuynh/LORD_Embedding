import sys
import os
sys.path.append(os.path.abspath("."))       # In order to see 'lord_proxy'

import pandas as pd
from sklearn.model_selection import StratifiedKFold

import time, glob
from datetime import datetime
import subprocess

from lord_proxy import lord, utilities
from embedding import utils



def run_cross_validate(data_path, base_dir, cv_folds=10, m=0.1):
    data = pd.read_csv(data_path, dtype='string')   #  Java LORD needs all data as string

    # Split features and target
    target_column = data.columns[-1]
    X = data.drop(columns=[target_column])
    y = data[target_column]

    # Create KFold object
    kf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    
    # for LORD embedding
    embed_accuracies = []
    embed_f1s = []
    embed_rulecounts = []
    embed_rulelengths = []
    embed_runtimes = []
    embed_results = {"rule_lengths": embed_rulelengths, 
                     "rule_counts": embed_rulecounts,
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
        
        model = lord.LocalRuleClassifier_OneHotExporter(metric="MESTIMATE", metric_arg=m)
        # model = lord.LocalRuleClassifierE_OneHotExporter(metric="MESTIMATE", metric_arg=m)
        model.fit(X_train, y_train, file_chanel=False)
        y_pred = model.predict(X_test)
        model.export_onehot(output_dir, y_test.tolist())

        # apply JRIP on the embedding
        X_train.to_csv("x_train.csv", index=False)
        X_test.to_csv("x_test.csv", index=False)
        start = time.perf_counter()
        script_dir = os.path.dirname(os.path.abspath(__file__)) # directory of the script
        result = subprocess.run(
            ["python",
             os.path.join(script_dir, "subprocess_org_embed_jrip.py"),
             os.path.join(output_dir, "rules_onehot.csv"),
             os.path.join(output_dir, "train_onehot.csv"),
             os.path.join(output_dir, "test_onehot.csv"),
             "42"],
            capture_output=True,
            text=True
        )
        end = time.perf_counter()

        if result.returncode != 0:
            raise RuntimeError(result.stderr)
        embed_acc, embed_f1, rule_count, rule_length = result.stdout.strip().split(" ")
        
        embed_accuracies.append(float(embed_acc))
        embed_f1s.append(float(embed_f1))
        embed_rulecounts.append(int(rule_count))
        embed_rulelengths.append(float(rule_length))
        embed_runtimes.append(end-start)
        
        utils.remove_files(output_dir, ["csv", "txt"])

        utilities.store_result(os.path.join(base_dir, "results.txt"), embed_results)


######################
lord.start()

# data_paths = glob.glob("data/synthetic/*.csv", recursive=False)
data_paths = glob.glob("data/real/*.csv", recursive=False)

import argparse
parser = argparse.ArgumentParser(description="Provide: m-estimate argument")
parser.add_argument("--m", type=float, default=0.1)
args = parser.parse_args()

exp_dir = os.path.join("outputs/org_embed/jrip", f'm{args.m}_{datetime.now().strftime("%Y_%m_%d-%H_%M_%S")}')
for data_path in data_paths:
    filename = os.path.basename(data_path)
    file_name_no_ext = os.path.splitext(filename)[0]
    base_dir = os.path.join(exp_dir, file_name_no_ext)
    os.makedirs(base_dir, exist_ok=True)
    run_cross_validate(data_path, base_dir=base_dir, m=args.m)
