import sys
import os
sys.path.append(os.path.abspath("."))       # In order to see 'lord_proxy'

import pandas as pd
from sklearn.model_selection import StratifiedKFold

import time, glob
from datetime import datetime

from lord_proxy import utilities

from weka.core import jvm
from weka.core.converters import Loader
from weka.classifiers import Classifier, Evaluation
from weka.filters import Filter


def run_cross_validate(data_path, base_dir, cv_folds=10):
    print(f'Data file path: {data_path}')
    
    random_state = 42
    data = pd.read_csv(data_path)

    # Split features and target
    target_column = data.columns[-1]
    X = data.drop(columns=[target_column])
    y = data[target_column]

    # Create KFold object
    kf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    jvm.start(packages=True)
    loader = Loader(classname="weka.core.converters.CSVLoader")
    data = loader.load_file(data_path)
    data.class_is_last()

    # Convert string to nominal
    flt = Filter(classname="weka.filters.unsupervised.attribute.StringToNominal",
                options=["-R", "first-last"])
    flt.inputformat(data)
    data = flt.filter(data)
    # remove empty attributes
    flt = Filter(classname="weka.filters.unsupervised.attribute.RemoveUseless")
    flt.inputformat(data)
    data = flt.filter(data)

    # for results
    accuracies = []
    f1s = []
    runtimes = []
    rule_lengths = []
    rule_counts = []
    results = {"runtimes": runtimes, 
               "accuracies": accuracies,
               "f1s": f1s,
               "rule_lengths": rule_lengths,
               "rule_counts": rule_counts}
    
    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X, y), start=1):
        output_dir = os.path.join(base_dir, f'fold{fold_idx:02d}')
        os.makedirs(output_dir, exist_ok=True)

        train_set = data.subset(row_range=",".join(str(i+1) for i in train_idx))    # first row at 1, not zero-base
        test_set = data.subset(row_range=",".join(str(i+1) for i in test_idx))      # first row at 1, not zero-base
        
        start = time.perf_counter()
        model = Classifier(
            classname="weka.classifiers.rules.JRip",
            options=[
                "-O", "0",                      # optimization runs
                "-S", f"{random_state}"         # seed
            ]
        )
        model.build_classifier(train_set)
        eval = Evaluation(train_set)
        eval.test_model(model, test_set)
        end = time.perf_counter()

        accuracies.append(eval.percent_correct/100)
        n_classes = train_set.class_attribute.num_values
        macro_f1 = sum(eval.f_measure(i) for i in range(n_classes))/n_classes
        f1s.append(macro_f1)
        runtimes.append(end-start)

        # Rule count
        ruleset = model.jobject.getRuleset()
        rule_count = ruleset.size()
        rule_counts.append(rule_count)

        # store the rule set
        rule_length = 0
        class_attribute = train_set.class_attribute
        with open(os.path.join(output_dir, "ruleset.txt"), 'w') as f:
            for i in range(rule_count):
                rule = ruleset.get(i)
                rule_length += rule.getAntds().size()
                f.write(f"{rule.getAntds()} -> {class_attribute.value(int(rule.getConsequent()))}\n")
        rule_lengths.append(rule_length/rule_count)

    utilities.store_result(os.path.join(base_dir, "results.txt"), results)


######################
# data_paths = glob.glob("data/synthetic/*.csv", recursive=False)
data_paths = glob.glob("data/real/*.csv", recursive=False)
# data_paths = ["data/synthetic/005.csv"]
data_paths = ["data/real/connect-4.csv"]

exp_dir = os.path.join("outputs/other_algs/jrip", datetime.now().strftime("%Y_%m_%d-%H_%M_%S"))
for data_path in data_paths:
    filename = os.path.basename(data_path)
    file_name_no_ext = os.path.splitext(filename)[0]
    base_dir = os.path.join(exp_dir, file_name_no_ext)
    os.makedirs(base_dir, exist_ok=True)
    run_cross_validate(data_path, base_dir=base_dir)