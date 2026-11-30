import statistics
import pandas as pd


def store_result(file_path, results):
    """
        Values are rounded
    """

    with open(file_path, "w") as f:
        f.write('metrics,')
        alist = next(iter(results.values()))
        for idx in range(1, len(alist)+1):
            f.write(f'fold{idx:02d},')
        f.write('avg\n')
        
        for key, values in results.items():
            f.write(f'{key},')
            if key.__contains__("accuracies"):
                digit_n = 4
            elif key.__contains__("f1"):
                digit_n = 4
            elif key.__contains__("auc"):
                digit_n = 4
            elif key.__contains__("losses"):
                digit_n = 6
            else:
                digit_n = 2
            for value in values:
                if value:
                    f.write(f'{round(value, digit_n)},')
                else:
                    f.write(f'{value},')
            values = [x for x in values if x is not None]
            if len(values) > 0:
                f.write(f'{round(statistics.mean(values), digit_n)}\n')
            else:
                f.write(f'None\n')


def store_result_(file_path, results):
    """
        Keep full precision
    """

    with open(file_path, "w") as f:
        f.write('metrics,')
        alist = next(iter(results.values()))
        for idx in range(1, len(alist)+1):
            f.write(f'fold{idx:02d},')
        f.write('avg\n')
        
        for key, values in results.items():
            f.write(f'{key},')
            for value in values:
                f.write(f'{value},')
            values = [x for x in values if x is not None]
            f.write(f'{statistics.mean(values)}\n')



def store_prediction(y_test, y_pred, file_path):
    with open(file_path, "w") as f:
        f.write(f'y_test, y_pred, match\n')
        match = 0;
        for t, p in zip(y_test, y_pred):
            if t == p:
                match += 1
            f.write(f'{t}, {p}, {1 if t == p else 0}\n')
        f.write(f',,{match/len(y_test)}')


def store_data_split(X, y, file_path):
    if isinstance(X, pd.DataFrame) and isinstance(y, pd.Series):
        df = pd.concat([X, y], axis=1)
        df.to_csv(file_path, sep=",", index=False)
    else:
        raise TypeError(f"X/y should be Pandas DataFrame/Series. Unsupported type for X and/or y: {type(X)}, {type(y)}")