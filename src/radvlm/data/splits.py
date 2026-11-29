"""Patient/group-level splits: no group may appear in more than one split."""
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

def make_splits(df: pd.DataFrame, group_col: str, seed: int = 42, val: float = 0.10, test: float = 0.20):
    outer = GroupShuffleSplit(n_splits=1, test_size=test, random_state=seed)
    tv_idx, te_idx = next(outer.split(df, groups=df[group_col]))
    tv, te = df.iloc[tv_idx], df.iloc[te_idx]
    inner = GroupShuffleSplit(n_splits=1, test_size=val / (1 - test), random_state=seed)
    tr_idx, va_idx = next(inner.split(tv, groups=tv[group_col]))
    parts = {"train": tv.iloc[tr_idx], "val": tv.iloc[va_idx], "test": te}
    assert_no_overlap(parts, group_col)
    return parts

def assert_no_overlap(parts: dict, group_col: str) -> None:
    names = list(parts)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = set(parts[a][group_col]) & set(parts[b][group_col])
            assert not both, f"Leakage: {len(both)} {group_col} values in both {a} and {b}"
