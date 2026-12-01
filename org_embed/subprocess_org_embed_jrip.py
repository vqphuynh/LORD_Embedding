import sys
import os
sys.path.append(os.path.abspath("."))       # In order to see 'lord_proxy'


import numpy as np
import pandas as pd

from weka.core import jvm
from weka.classifiers import Classifier, Evaluation
import weka.core.jvm as jvm
from weka.core.converters import Loader
from weka.classifiers import Classifier
from weka.filters import Filter


from embedding.embedding import LordRuleEmbedding, generate_lordrule_embed


def prepare_data(rule_path: str, train_path: str, test_path: str):
    # Load embedding dataset
    embed_converter = LordRuleEmbedding(rule_path, embed_type='binary')
    X_train_e, y_train_e = generate_lordrule_embed(embed_converter, train_path)
    X_test_e, y_test_e = generate_lordrule_embed(embed_converter, test_path)
    train_len = len(X_train_e)

    X_e = np.vstack((X_train_e, X_test_e))
    X_e = pd.DataFrame(data=X_e, columns=[f"r_{i}" for i in range(X_e.shape[1])])
    y = np.concatenate((np.squeeze(y_train_e, axis=1), np.squeeze(y_test_e, axis=1)))

    X_train_o = pd.read_csv("x_train.csv")
    X_test_o = pd.read_csv("x_test.csv")
    X_o = pd.concat([X_train_o, X_test_o], axis=0, ignore_index=True)

    df = pd.concat([X_o, X_e], axis=1)
    df["class"] = y
    df.to_csv("tmp_oe.csv", index=False)

    loader = Loader(classname="weka.core.converters.CSVLoader")
    data = loader.load_file("tmp_oe.csv")
    data.class_is_last()
    # remove empty attributes
    flt = Filter(classname="weka.filters.unsupervised.attribute.RemoveUseless")
    flt.inputformat(data)
    data = flt.filter(data)
    # Convert numeric to nominal
    flt = Filter(classname="weka.filters.unsupervised.attribute.NumericToNominal",
                options=["-R", "last"])
    flt.inputformat(data)
    data = flt.filter(data)
    # Convert string to nominal
    flt = Filter(classname="weka.filters.unsupervised.attribute.StringToNominal",
                options=["-R", "first-last"])
    flt.inputformat(data)
    data = flt.filter(data)
    
    train_set = data.subset(row_range=f'{1}-{train_len}')
    test_set = data.subset(row_range=f'{train_len+1}-{data.num_instances}')

    return train_set, test_set



def main(rule_path: str, train_path: str, test_path: str, random_state: int):
    train_set, test_set = prepare_data(rule_path, train_path, test_path)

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

    acc = eval.percent_correct/100
    n_classes = train_set.class_attribute.num_values
    macro_f1 = sum(eval.f_measure(i) for i in range(n_classes))/n_classes

    # Rule count
    ruleset = model.jobject.getRuleset()
    rule_count = ruleset.size()

    # rule length
    rule_length = 0
    for i in range(rule_count):
        rule = ruleset.get(i)
        rule_length += rule.getAntds().size()
    rule_length = rule_length/rule_count

    print(acc, macro_f1, rule_count, rule_length)


rule_path = sys.argv[1]
train_path = sys.argv[2]
test_path = sys.argv[3]
random_state = int(sys.argv[4])
jvm.start(packages=True)
main(rule_path, train_path, test_path, random_state)