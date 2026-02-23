from __future__ import annotations
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def get_all_labels(root_dir: Path):
    op_dir = Path(root_dir) / "Operation_csv_data"
    return sorted([p.name for p in op_dir.iterdir() if p.is_dir()])


def _build_canonical_cols(op_dir: Path, labels: list[str], max_files_per_label: Optional[int] = None) -> list[str]:
    """
    用“列名并集”作为 canonical_cols，解决 SLBIC 多出来的 WPCS/WPFW/WPMU 被丢掉的问题。
    max_files_per_label=None 表示每类扫全部文件（避免漏列）；为整数时只扫每类前 N 个文件（兼容旧行为）。
    """
    cols = set()
    for lab in labels:
        lab_dir = op_dir / lab
        if not lab_dir.exists():
            continue
        files = sorted(lab_dir.glob("*.csv"))
        if max_files_per_label is not None:
            files = files[:max_files_per_label]
        for p in files:
            try:
                df = pd.read_csv(p, nrows=1)
                cols.update([c for c in df.columns if c != "TIME"])
            except Exception:
                continue
    canonical = sorted(cols)
    assert len(canonical) > 0, "canonical_cols 为空：请检查数据路径/文件格式"
    return canonical


def load_splits_by_file(
    root_dir,
    labels,
    canonical_cols=None,
    window_size=50,
    stride=10,
    max_rows=301,
    test_size=0.2,
    val_size=0.1,
    seed=42,
):
    """
    按“文件”做 train/val/test 划分，然后每个文件再切窗。
    返回：X_train,y_train,X_val,y_val,X_test,y_test,label_mapping,class_names,meta
    meta 里会包含每个 split 的 window->file_id 映射与 file_paths，供文件级评估使用。
    """
    root_dir = Path(root_dir)
    op_dir = root_dir / "Operation_csv_data"
    assert op_dir.exists(), f"找不到目录: {op_dir}"

    # 1) 收集文件
    file_paths, file_labels = [], []
    for lab in labels:
        lab_dir = op_dir / lab
        assert lab_dir.exists(), f"找不到类别目录: {lab_dir}"
        for p in sorted(lab_dir.glob("*.csv")):
            file_paths.append(p)
            file_labels.append(lab)

    # 2) 过滤掉行数 < window_size 的文件（避免 0 窗口）
    filtered_paths, filtered_labels = [], []
    for p, lab in zip(file_paths, file_labels):
        try:
            n_rows = pd.read_csv(p, usecols=[0]).shape[0]
        except Exception:
            n_rows = pd.read_csv(p).shape[0]
        if n_rows >= window_size:
            filtered_paths.append(p)
            filtered_labels.append(lab)
    file_paths, file_labels = filtered_paths, filtered_labels
    assert len(file_paths) > 0, "过滤后没有可用文件（请检查 window_size 或数据路径）"

    # 3) canonical_cols：默认用列名并集（全量文件，避免漏列）；若外部传入（如 unknown/OOD）则强制对齐
    if canonical_cols is None:
        canonical_cols = _build_canonical_cols(op_dir, labels, max_files_per_label=None)
    else:
        canonical_cols = list(canonical_cols)

    # 4) 文件级划分：先 test，再从 train_temp 里切 val（可选）
    label_counts = pd.Series(file_labels).value_counts()
    n_files = len(file_labels)
    n_classes = int(label_counts.shape[0])
    n_test = int(np.ceil(test_size * n_files))

    can_stratify = (
        (label_counts.min() >= 2)
        and (n_classes >= 2)
        and (n_test >= n_classes)
        and ((n_files - n_test) >= n_classes)
    )
    stratify_labels = file_labels if can_stratify else None
    if not can_stratify:
        print("[Warn] stratify disabled (some classes have <2 files or split too small):",
              label_counts[label_counts < 2].to_dict())

    train_temp_files, test_files, train_temp_labs, test_labs = train_test_split(
        file_paths,
        file_labels,
        test_size=test_size,
        random_state=seed,
        stratify=stratify_labels,
    )

    if val_size <= 0:
        train_files, train_labs = train_temp_files, train_temp_labs
        val_files, val_labs = [], []
    else:
        val_ratio = val_size / max(1e-8, (1.0 - test_size))
        temp_counts = pd.Series(train_temp_labs).value_counts()
        n_temp = len(train_temp_labs)
        n_classes2 = int(temp_counts.shape[0])
        n_val = int(np.ceil(val_ratio * n_temp))

        can_stratify2 = (
            (temp_counts.min() >= 2)
            and (n_classes2 >= 2)
            and (n_val >= n_classes2)
            and ((n_temp - n_val) >= n_classes2)
        )
        stratify2 = train_temp_labs if can_stratify2 else None

        train_files, val_files, train_labs, val_labs = train_test_split(
            train_temp_files,
            train_temp_labs,
            test_size=val_ratio,
            random_state=seed,
            stratify=stratify2,
        )

    lab2id = {lab: i for i, lab in enumerate(labels)}
    label_mapping = {i: lab for lab, i in lab2id.items()}

    def files_to_windows(files, labs):
        if len(files) == 0:
            X = np.zeros((0, window_size, len(canonical_cols), 1), dtype=np.float32)
            y = np.zeros((0,), dtype=np.int64)
            fids = np.zeros((0,), dtype=np.int64)
            return X, y, fids, []

        X_list, y_list, fid_list = [], [], []
        file_paths_out = []

        for fid, (p, lab) in enumerate(zip(files, labs)):
            df = pd.read_csv(p)
            df = df.drop(columns=["TIME"], errors="ignore")
            df = df.reindex(columns=canonical_cols, fill_value=0.0)
            df = df.apply(pd.to_numeric, errors="coerce").fillna(0.0)

            arr = df.to_numpy(np.float32)[:max_rows]
            T = arr.shape[0]

            for i in range(0, T - window_size + 1, stride):
                w = arr[i: i + window_size, :]
                X_list.append(w[..., None])  # (window, feat, 1)
                y_list.append(lab2id[lab])
                fid_list.append(fid)

            file_paths_out.append(str(p))

        X = np.stack(X_list).astype(np.float32)
        y = np.array(y_list, dtype=np.int64)
        fids = np.array(fid_list, dtype=np.int64)
        return X, y, fids, file_paths_out

    X_train, y_train, train_fids, train_file_paths = files_to_windows(train_files, train_labs)
    X_val,   y_val,   val_fids,   val_file_paths   = files_to_windows(val_files,   val_labs)
    X_test,  y_test,  test_fids,  test_file_paths  = files_to_windows(test_files,  test_labs)

    meta = {
        "canonical_cols": canonical_cols,
        "train_file_ids": train_fids,
        "val_file_ids": val_fids,
        "test_file_ids": test_fids,
        "train_file_paths": train_file_paths,
        "val_file_paths": val_file_paths,
        "test_file_paths": test_file_paths,
    }
    return X_train, y_train, X_val, y_val, X_test, y_test, label_mapping, labels, meta


def zscore_fit(X_train, eps=1e-6):
    mean = X_train.mean(axis=(0, 1), keepdims=True)
    std = X_train.std(axis=(0, 1), keepdims=True) + eps
    return mean, std


def zscore_apply(X, mean, std):
    return (X - mean) / std

# =========================
# Backward-compatible wrappers
# 让旧代码还能 import: load_and_preprocess_data / zscore_train_test
# =========================

def load_and_preprocess_data(
    root_dir,
    labels,
    window_size=50,
    stride=10,
    max_rows=301,
    test_size=0.2,
    val_size=0.0,
    seed=42,
    canonical_cols=None,     # 允许外部强制对齐特征列修复Unknown 广播报错
    return_file_ids=False,
    return_val=False,        # 需要 X_val/y_val 时设 True
):
    """
    兼容旧版 train.py 的接口，同时支持：
    - canonical_cols 对齐（用于 Unknown/OOD 与 Known 使用同一套特征维度）
    - val_size 文件级切分（避免窗口级泄漏）
    - return_val=True 时返回 (train, val, test)
    """
    X_train, y_train, X_val, y_val, X_test, y_test, label_mapping, class_names, meta = load_splits_by_file(
        root_dir,
        labels,
        canonical_cols=canonical_cols,
        window_size=window_size,
        stride=stride,
        max_rows=max_rows,
        test_size=test_size,
        val_size=val_size,
        seed=seed,
    )

    if return_file_ids:
        meta2 = {
            "canonical_cols": meta.get("canonical_cols"),
            "train_file_ids": meta.get("train_file_ids"),
            "val_file_ids": meta.get("val_file_ids"),
            "test_file_ids": meta.get("test_file_ids"),
            "train_file_paths": meta.get("train_file_paths"),
            "val_file_paths": meta.get("val_file_paths"),
            "test_file_paths": meta.get("test_file_paths"),
        }
    else:
        meta2 = None

    if return_val:
        if return_file_ids:
            return X_train, y_train, X_val, y_val, X_test, y_test, label_mapping, class_names, meta2
        else:
            return X_train, y_train, X_val, y_val, X_test, y_test, label_mapping, class_names

    # 旧版返回：只给 train/test
    if return_file_ids:
        return X_train, y_train, X_test, y_test, label_mapping, class_names, meta2
    return X_train, y_train, X_test, y_test, label_mapping, class_names



def zscore_train_test(X_train, X_test, eps=1e-6):
    """
    兼容旧版 zscore_train_test 接口
    """
    mean, std = zscore_fit(X_train, eps=eps)
    return zscore_apply(X_train, mean, std), zscore_apply(X_test, mean, std), mean, std
