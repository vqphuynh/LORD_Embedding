import sys
import os
sys.path.append(os.path.abspath("."))       # In order to see 'lord_proxy'

import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score

import glob
import time

import embedding
from lord_proxy import lord, utilities


def run_cross_validate(file_path, target_column_index, base_dir, cv_folds=10, m_estimate=0.1):
    data = pd.read_csv(file_path, dtype='string')   #  Java LORD needs all data as string

    # Split features and target
    X = data.drop(data.columns[target_column_index], axis=1)
    y = data.iloc[:, target_column_index]

    # Create KFold object
    kf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

    # Iterate over folds
    train_accuracies, test_accuracies, runtimes, rule_lengths, rule_counts = [], [], [], [], []
    lord_results = {"rule_lengths": rule_lengths, 
                    "rule_counts": rule_counts, 
                    "runtimes": runtimes, 
                    "train_accuracies": train_accuracies,
                    "test_accuracies": test_accuracies}
    

    train_mixed, train_mixed_false, train_consistent_true, train_consistent_false, train_not_cover, train_coverage = [], [], [], [], [], []
    train_statistic = {
        'mixed': train_mixed, 
        'mixed_false': train_mixed_false,
        'consistent_true': train_consistent_true, 
        'consistent_false': train_consistent_false, 
        'not_cover': train_not_cover,
        'coverage_rate': train_coverage
    }
    
    test_mixed, test_mixed_false, test_consistent_true, test_consistent_false, test_not_cover, test_coverage = [], [], [], [], [], []
    test_statistic = {
        'mixed': test_mixed, 
        'mixed_false': test_mixed_false,
        'consistent_true': test_consistent_true, 
        'consistent_false': test_consistent_false,
        'not_cover': test_not_cover,
        'coverage_rate': test_coverage
    }
    
    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X, y), start=1):
        output_dir = os.path.join(base_dir, f'fold{fold_idx:02d}')
        os.makedirs(output_dir, exist_ok=True)

        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        print(f"Fold {fold_idx}")
        print("X_train shape:", X_train.shape, "X_test shape:", X_test.shape)
        print("y_train length:", len(y_train), "y_test length:", len(y_test))
        
        start = time.perf_counter()
        model = lord.LocalRuleClassifier_OneHotExporter(metric_arg=m_estimate)
        model.fit(X_train, y_train, file_chanel=False)
        y_pred = model.predict(X_test)
        end = time.perf_counter()

        acc = accuracy_score(y_test.tolist(), y_pred)
        test_accuracies.append(acc)
        runtimes.append(end-start)
        rule_counts.append(model.get_rule_count())
        rule_lengths.append(model.get_avg_rule_length())
        
        model.export_onehot(output_dir, y_test.tolist())

        train_acc = accuracy_score(y_train.tolist(), model.predict(X_train))
        train_accuracies.append(train_acc)
        # utilities.store_data_split(X_train, y_train, os.path.join(output_dir, f"train_{fold_idx:02d}.csv"))
        # utilities.store_data_split(X_test, y_test, os.path.join(output_dir, f"test_{fold_idx:02d}.csv"))
        # utilities.store_prediction(y_test, y_pred, os.path.join(output_dir, f"prediction_{fold_idx:02d}.csv"))

        # Investigate and store lord rule embedding
        # train_onehot * rules_onehot = train_embed
        # test_onehot * rule_onehot = test_embed
        embed_converter = embedding.LordRuleEmbedding(os.path.join(output_dir, "rules_onehot.csv"), embed_type='heu')
        statistic = embedding.investigate_and_store_lordrule_embed(embed_converter,
                                                                os.path.join(output_dir, "train_onehot.csv"),
                                                                os.path.join(output_dir, "train_embed.csv"))
        train_mixed.append(statistic[0])
        train_mixed_false.append(statistic[1])
        train_consistent_true.append(statistic[2])
        train_consistent_false.append(statistic[3])
        train_not_cover.append(statistic[4])
        train_coverage.append(statistic[5])

        statistic = embedding.investigate_and_store_lordrule_embed(embed_converter,
                                                                os.path.join(output_dir, "test_onehot.csv"),
                                                                os.path.join(output_dir, "test_embed.csv"))
        test_mixed.append(statistic[0])
        test_mixed_false.append(statistic[1])
        test_consistent_true.append(statistic[2])
        test_consistent_false.append(statistic[3])
        test_not_cover.append(statistic[4])
        test_coverage.append(statistic[5])
    
    utilities.store_result_(os.path.join(base_dir, "lord_results.csv"), lord_results)
    utilities.store_result_(os.path.join(base_dir, "train_statistic.csv"), train_statistic)
    utilities.store_result_(os.path.join(base_dir, "test_statistic.csv"), test_statistic)


######################
lord.start()
# file_paths = glob.glob("data/synthetic/*.csv", recursive=False)
file_paths = glob.glob("data/real/*.csv", recursive=False)
m_estimante_values = [0, 0.1, 5, 10, 15, 20, 25, 30, 35]

# file_paths = glob.glob("data/real/german.csv", recursive=False)
# m_estimante_values = [35]

for m_estimate in m_estimante_values:
    for file_path in file_paths:
        filename = os.path.basename(file_path)
        file_name_no_ext = os.path.splitext(filename)[0]
        base_dir = os.path.join(f"outputs/embedding/statistic/real/m{m_estimate}", file_name_no_ext)
        # base_dir = os.path.join(f"outputs/embedding/statistic/synthetic/m{m_estimate}", file_name_no_ext)
        os.makedirs(base_dir, exist_ok=True)
        run_cross_validate(file_path, target_column_index=-1, base_dir=base_dir, m_estimate=m_estimate)
