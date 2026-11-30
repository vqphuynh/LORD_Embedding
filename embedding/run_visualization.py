import sys
import os
sys.path.append(os.path.abspath("."))       # In order to see 'lord_proxy'

import pandas as pd
from sklearn.model_selection import StratifiedKFold

import glob

import embedding
from lord_proxy import lord


import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import umap


def scatter_visualize(X, y, X_e, y_e, file_path):
    fig, axes = plt.subplots(1, 2, figsize=(14,6), sharex=True, sharey=True)

    sns.scatterplot(
        x=X[:, 0], y=X[:, 1],
        hue=y,
        palette="tab10",
        alpha=0.7,
        s=40,
        ax=axes[0]
    )
    axes[0].set_title("Original")

    sns.scatterplot(
        x=X_e[:, 0], y=X_e[:, 1],
        hue=y_e,
        palette="tab10",
        alpha=0.7,
        s=40,
        ax=axes[1]
    )
    axes[1].set_title("Embedding")

    plt.tight_layout()
    plt.savefig(file_path)


def density_visualize(X, y, X_e, y_e, file_path):
    fig, axes = plt.subplots(1, 2, figsize=(14,6), sharex=True, sharey=True)

    for cls in np.unique(y):
        sns.kdeplot(
            x=X[y == cls, 0],
            y=X[y == cls, 1],
            fill=True,
            alpha=0.3,
            ax=axes[0],
            label=f"Class {cls}"
        )
    axes[0].set_title("Original")

    for cls in np.unique(y_e):
        sns.kdeplot(
            x=X_e[y_e == cls, 0],
            y=X_e[y_e == cls, 1],
            fill=True,
            alpha=0.3,
            ax=axes[1],
            label=f"Class {cls}"
        )
    axes[1].set_title("Embedding")

    plt.tight_layout()
    plt.savefig(file_path)


def prepare_original_data(file_path):
    data = pd.read_csv(file_path)
    target_col = data.columns[-1]
    X = data.drop(columns=[target_col])
    y = data[target_col].values
    y_encoded, uniques = pd.factorize(y)    # uniques is a list of distinct values

    num_cols = X.select_dtypes(include=["int64", "float64"]).columns
    cat_cols = X.select_dtypes(include=["object", "category"]).columns
    num_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    encoder = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )
    X_encoded = encoder.fit_transform(X)

    return X_encoded, y_encoded


def prepare_embeding_data(train_file_path, test_file_path):
    train_data = pd.read_csv(train_file_path, header=None)
    test_data = pd.read_csv(test_file_path, header=None)
    data = pd.concat([train_data, test_data], axis=0, ignore_index=True)
    target_col = data.columns[-1]
    X = data.drop(columns=[target_col])
    y = data[target_col].values

    return X, y


def umap_transformation(X):
    umap_model = umap.UMAP(
        n_neighbors=30,
        min_dist=0.1,
        n_components=2,
        metric="euclidean",
        random_state=42
    )
    return umap_model.fit_transform(X)


def run_visualize(file_path, target_column_index, base_dir, image_base_dir, cv_folds=10, m_estimate=0.1):
    print(f'\nInput data file path: {file_path}')
    data = pd.read_csv(file_path, dtype='string')   #  Java LORD needs all data as string

    # Split features and target
    X = data.drop(data.columns[target_column_index], axis=1)
    y = data.iloc[:, target_column_index]

    # Create KFold object
    kf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

    # Iterate over folds
    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X, y), start=1):
        output_dir = os.path.join(base_dir, f'fold{fold_idx:02d}')
        os.makedirs(output_dir, exist_ok=True)

        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        print(f"Fold {fold_idx}")
        print("X_train shape:", X_train.shape, "X_test shape:", X_test.shape)
        print("y_train length:", len(y_train), "y_test length:", len(y_test))
        
        model = lord.LocalRuleClassifier_OneHotExporter(metric_arg=m_estimate)
        model.fit(X_train, y_train, file_chanel=False)
        y_pred = model.predict(X_test)
        model.export_onehot(output_dir, y_test.tolist())

        # Investigate and store lord rule embedding
        # train_onehot * rules_onehot = train_embed
        # test_onehot * rule_onehot = test_embed
        embed_converter = embedding.LordRuleEmbedding(os.path.join(output_dir, "rules_onehot.csv"), embed_type='heu')
        embedding.store_lordrule_embed(embed_converter,
                                        os.path.join(output_dir, "train_onehot.csv"),
                                        os.path.join(output_dir, "train_embed.csv"))
        embedding.store_lordrule_embed(embed_converter,
                                        os.path.join(output_dir, "test_onehot.csv"),
                                        os.path.join(output_dir, "test_embed.csv"))
        break   # only visualize for the first split way.

    X, y = prepare_original_data(file_path)
    X_e, y_e = prepare_embeding_data(os.path.join(output_dir, "train_embed.csv"), 
                                     os.path.join(output_dir, "test_embed.csv"))
    X = umap_transformation(X)
    X_e = umap_transformation(X_e)
    
    scatter_visualize(X, y, X_e, y_e, os.path.join(image_base_dir, f'{os.path.splitext(os.path.basename(file_path))[0]}_scatter_m{m_estimate}.pdf'))
    density_visualize(X, y, X_e, y_e, os.path.join(image_base_dir, f'{os.path.splitext(os.path.basename(file_path))[0]}_density_m{m_estimate}.pdf'))
    
    


######################
lord.start()
# file_paths = glob.glob("data/synthetic/*.csv", recursive=False)
file_paths = glob.glob("data/real/*.csv", recursive=False)
m_estimante_values = [15, 25, 35]

# file_paths = glob.glob("data/real/vote.csv", recursive=False)
# m_estimante_values = [35]

image_base_dir = os.path.join('outputs', 'images')
os.makedirs(image_base_dir, exist_ok=True)

for m_estimate in m_estimante_values:
    for file_path in file_paths:
        filename = os.path.basename(file_path)
        file_name_no_ext = os.path.splitext(filename)[0]
        base_dir = os.path.join(f"outputs/embedding/visual/real/m{m_estimate}", file_name_no_ext)
        # base_dir = os.path.join(f"outputs/embedding/visual/synthetic/m{m_estimate}", file_name_no_ext)
        os.makedirs(base_dir, exist_ok=True)
        run_visualize(file_path, target_column_index=-1, base_dir=base_dir, image_base_dir=image_base_dir, m_estimate=m_estimate)
