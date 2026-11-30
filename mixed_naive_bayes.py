import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB, BernoulliNB, CategoricalNB
from sklearn.preprocessing import OrdinalEncoder



class MixedNaiveBayes:
    def __init__(self):
        self.gnb = GaussianNB()
        self.bnb = BernoulliNB()
        self.cnb = CategoricalNB()
        self.classes_ = None
        self.class_log_prior_ = None


    def fit(self, X_num, X_bin, X_cat, y):
        """
        X_num : continuous numeric features
        X_bin : binary 0/1 features
        X_cat : categorical integer encoded features
        """

        self.classes_, counts = np.unique(y, return_counts=True)
        self.class_log_prior_ = np.log(counts / counts.sum())

        if X_num is not None and X_num.shape[1] > 0:
            self.gnb.fit(X_num, y)

        if X_bin is not None and X_bin.shape[1] > 0:
            self.bnb.fit(X_bin, y)

        if X_cat is not None and X_cat.shape[1] > 0:
            self.cnb.fit(X_cat, y)



    def predict(self, X_num, X_bin, X_cat, return_prob=False):
        logp = self.predict_log_proba(X_num, X_bin, X_cat)
        idx = np.argmax(logp, axis=1)
        if return_prob:
            return self.classes_[idx], np.exp(logp)
        else:
            return self.classes_[idx]
    


    def predict_log_proba(self, X_num, X_bin, X_cat):
        if X_num is not None:
            n = len(X_num)
        elif X_bin is not None:
            n = len(X_bin)
        else:
            n = len(X_cat)
        logp = np.tile(self.class_log_prior_, (n, 1))

        if X_num is not None and X_num.shape[1] > 0:
            logp += self._log_conditional_proba(self.gnb, X_num)

        if X_bin is not None and X_bin.shape[1] > 0:
            logp += self._log_conditional_proba(self.bnb, X_bin)

        if X_cat is not None and X_cat.shape[1] > 0:
            logp += self._log_conditional_proba(self.cnb, X_cat)

        return logp
    


    def _log_conditional_proba(self, model, X):
        if X is None or X.shape[1] == 0:
            return 0

        total = model.predict_log_proba(X)
        prior = self.class_log_prior_
        return total - prior


    
def split_feature_types(X):
    num_cols = []
    bin_cols = []
    cat_cols = []

    X = X.copy()

    for col in X.columns:
        unique_vals = X[col].dropna().unique()
        n_unique = len(unique_vals)

        if X[col].dtype == 'object' or str(X[col].dtype) == 'category':
            cat_cols.append(col)
        elif set(unique_vals).issubset({0, 1}):
            bin_cols.append(col)
        elif pd.api.types.is_integer_dtype(X[col]) and n_unique <= 25:
            cat_cols.append(col)
        else:
            num_cols.append(col)

    return num_cols, bin_cols, cat_cols


def encode_cat_features(X_cat):
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    X_cat_enc = pd.DataFrame(
        enc.fit_transform(X_cat),
        columns=X_cat.columns,
        index=X_cat.index
    )
    X_cat_enc = X_cat_enc.astype(int)
    return X_cat_enc, enc