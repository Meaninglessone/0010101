"""
离线评估：仅加载 runs/best.pt，在 Test 集与 OOD 上评估并保存指标与图。
不训练，数据划分与 config.SEED 一致以复现训练时的 test/val 集。
"""
import json
import numpy as np
import torch
from pathlib import Path
import matplotlib.pyplot as plt

try:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
except Exception:
    pass

from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from torch.utils.data import TensorDataset, DataLoader

from config import (
    KNOWN_LABELS, WINDOW_SIZE, STRIDE, MAX_ROWS,
    NUM_TEST_SAMPLES, OOD_QUANTILE, default_root_project_data, SEED,
)
from data import load_and_preprocess_data, zscore_train_test, get_all_labels
from models import BayesianFaultDiagnosisNet, mc_predict
from train import file_level_acc_from_windows, to_torch_X


def main():
    ROOT = default_root_project_data()
    out_dir = Path(__file__).resolve().parents[1] / "runs"
    best_path = out_dir / "best.pt"

    if not best_path.exists():
        print(f"[EvalOnly] 未找到 {best_path}，请先训练并保存 best.pt")
        return

    print("[EvalOnly] 离线评估：仅加载 best.pt，不训练")
    print("ROOT =", ROOT)

    # 与 train.py 一致：Known 划分
    all_labels = get_all_labels(ROOT)
    unknown_labels = [x for x in all_labels if x not in KNOWN_LABELS]
    print("Known:", KNOWN_LABELS)
    print("Unknown(OOD):", unknown_labels)

    X_train, y_train, X_val, y_val, X_test, y_test, label_mapping, class_names, meta = load_and_preprocess_data(
        ROOT, KNOWN_LABELS,
        window_size=WINDOW_SIZE, stride=STRIDE, max_rows=MAX_ROWS,
        test_size=0.2, val_size=0.1, seed=SEED,
        canonical_cols=None,
        return_file_ids=True,
        return_val=True,
    )
    test_file_ids = meta["test_file_ids"]
    val_file_ids = meta["val_file_ids"]
    canonical_cols = meta["canonical_cols"]

    # 标准化：优先用 best.pt 里保存的 z_mean/z_std，否则用当前 train 拟合
    try:
        ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(best_path, map_location="cpu")
    extra = ckpt.get("extra", {})
    z_mean = extra.get("z_mean")
    z_std = extra.get("z_std")
    if z_mean is None or z_std is None:
        X_train, X_test, z_mean, z_std = zscore_train_test(X_train, X_test)
        print("[EvalOnly] checkpoint 无 z_mean/z_std，已用当前 train 拟合")
    else:
        z_mean = np.asarray(z_mean, dtype=np.float32)
        z_std = np.asarray(z_std, dtype=np.float32)
        X_test = (X_test - z_mean) / z_std
    X_val = (X_val - z_mean) / z_std

    # Unknown（OOD）
    X_unknown = None
    y_unknown = None
    multi_file_ood_class_ids = []
    single_file_ood_classes = []
    if len(unknown_labels) > 0:
        Xu_tr, yu_tr, Xu_val, yu_val, Xu_te, yu_te, _, _ = load_and_preprocess_data(
            ROOT, unknown_labels,
            window_size=WINDOW_SIZE, stride=STRIDE, max_rows=MAX_ROWS,
            test_size=0.5, val_size=0.0, seed=SEED,
            canonical_cols=canonical_cols,
            return_val=True,
        )
        X_unknown = np.concatenate([Xu_tr, Xu_te], axis=0)
        y_unknown = np.concatenate([yu_tr, yu_te], axis=0)
        X_unknown = (X_unknown - z_mean) / z_std
        op_dir = ROOT / "Operation_csv_data"
        ood_file_counts = {lab: len(list((op_dir / lab).glob("*.csv"))) for lab in unknown_labels if (op_dir / lab).exists()}
        multi_file_ood_class_ids = [i for i, lab in enumerate(unknown_labels) if ood_file_counts.get(lab, 0) >= 2]
        single_file_ood_classes = [lab for lab in unknown_labels if ood_file_counts.get(lab, 0) < 2]

    # DataLoaders
    X_val_t = to_torch_X(X_val)
    y_val_t = torch.tensor(y_val, dtype=torch.long)
    X_test_t = to_torch_X(X_test)
    y_test_t = torch.tensor(y_test, dtype=torch.long)
    val_loader = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=64, shuffle=False)
    test_loader = DataLoader(TensorDataset(X_test_t, y_test_t), batch_size=64, shuffle=False)

    unknown_loader = None
    if X_unknown is not None and len(X_unknown) > 0:
        X_unk_t = to_torch_X(X_unknown)
        unk_dummy = torch.zeros(X_unk_t.size(0), dtype=torch.long)
        unknown_loader = DataLoader(TensorDataset(X_unk_t, unk_dummy), batch_size=64, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device =", device)

    model = BayesianFaultDiagnosisNet(num_classes=len(KNOWN_LABELS)).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    best_acc_report = float(ckpt.get("best_known_test_acc", 0))
    print(f"[EvalOnly] Loaded best.pt (Val 选出, best_known_test_acc={best_acc_report:.4f}). 下面为 Test 与 OOD 评估结果.\n")

    # Test 集预测
    all_entropies, all_mi, all_preds_test, all_labels_test = [], [], [], []
    last_prob_list, last_labels_test, last_file_id_list = [], [], []
    offset = 0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            preds, mean_prob, entropy, mi = mc_predict(model, xb, num_samples=NUM_TEST_SAMPLES)
            bsz = xb.size(0)
            batch_fids = test_file_ids[offset : offset + bsz]
            offset += bsz
            all_entropies.extend(entropy.cpu().numpy())
            all_mi.extend(mi.cpu().numpy())
            all_preds_test.extend(preds.cpu().numpy())
            all_labels_test.extend(yb.cpu().numpy())
            last_prob_list.extend(mean_prob.cpu().numpy())
            last_labels_test.extend(yb.cpu().numpy())
            last_file_id_list.extend(batch_fids)

    # Val 熵 → OOD 阈值
    val_ent = []
    with torch.no_grad():
        for xb, _ in val_loader:
            xb = xb.to(device)
            _, _, entropy, _ = mc_predict(model, xb, num_samples=NUM_TEST_SAMPLES)
            val_ent.extend(entropy.cpu().numpy())
    ood_threshold = float(np.quantile(np.array(val_ent), OOD_QUANTILE))
    print(f"OOD threshold (q={OOD_QUANTILE}) = {ood_threshold:.4f}")

    ent_known = np.array(all_entropies, dtype=np.float32)
    ent_unknown = np.array([], dtype=np.float32)
    score_mp_known = 1.0 - np.array([float(np.max(p)) for p in last_prob_list], dtype=np.float32)
    score_mp_unknown = np.array([], dtype=np.float32)

    if unknown_loader is not None:
        unk_ent, unk_mp, unk_mi = [], [], []
        with torch.no_grad():
            for xb, _ in unknown_loader:
                xb = xb.to(device)
                _, mean_prob, entropy, mi = mc_predict(model, xb, num_samples=NUM_TEST_SAMPLES)
                unk_ent.extend(entropy.cpu().numpy())
                unk_mp.extend((1.0 - mean_prob.max(dim=1)[0].cpu().numpy()).tolist())
                unk_mi.extend(mi.cpu().numpy())
        ent_unknown = np.array(unk_ent, dtype=np.float32)
        score_mp_unknown = np.array(unk_mp, dtype=np.float32)
        mi_known = np.array(all_mi, dtype=np.float32)
        mi_unknown = np.array(unk_mi, dtype=np.float32)

        y_ood = np.concatenate([np.zeros(len(ent_known)), np.ones(len(ent_unknown))])
        scores_ent = np.concatenate([ent_known, ent_unknown])
        scores_mp = np.concatenate([score_mp_known, score_mp_unknown])
        scores_mi = np.concatenate([mi_known, mi_unknown])
        auroc_ent = roc_auc_score(y_ood, scores_ent)
        auroc_mp = roc_auc_score(y_ood, scores_mp)
        auroc_mi = roc_auc_score(y_ood, scores_mi)

        known_accept = (ent_known <= ood_threshold).mean()
        unk_reject = (ent_unknown > ood_threshold).mean()
        thr_mp = float(np.quantile(score_mp_known, OOD_QUANTILE))
        unk_reject_mp = (score_mp_unknown > thr_mp).mean()

        print(f"OOD AUROC(entropy) = {auroc_ent:.4f} | AUROC(1-mp) = {auroc_mp:.4f} | AUROC(MI) = {auroc_mi:.4f}  [全部 Unknown]")
        print("[OOD] MI 更偏认知不确定性；阈值可按业务做 trade-off 曲线")
        if y_unknown is not None and len(multi_file_ood_class_ids) > 0:
            mask = np.isin(y_unknown, multi_file_ood_class_ids)
            n_multi = int(mask.sum())
            if n_multi >= 1 and (len(ent_known) + n_multi) >= 2:
                y_ood_m = np.concatenate([np.zeros(len(ent_known)), np.ones(n_multi)])
                s_ent_m = np.concatenate([ent_known, ent_unknown[mask]])
                s_mp_m = np.concatenate([score_mp_known, score_mp_unknown[mask]])
                s_mi_m = np.concatenate([mi_known, mi_unknown[mask]])
                auroc_ent_m = roc_auc_score(y_ood_m, s_ent_m)
                auroc_mp_m = roc_auc_score(y_ood_m, s_mp_m)
                auroc_mi_m = roc_auc_score(y_ood_m, s_mi_m)
                print(f"OOD AUROC(ent)= {auroc_ent_m:.4f} | AUROC(1-mp)= {auroc_mp_m:.4f} | AUROC(MI)= {auroc_mi_m:.4f}  [仅多文件类]")
        if single_file_ood_classes:
            print(f"[OOD] 单文件类（仅作定性）: {single_file_ood_classes}")
        print(f"Known accept = {known_accept*100:.2f}% | Unknown reject(ent) = {unk_reject*100:.2f}% | Unknown reject(1-mp) = {unk_reject_mp*100:.2f}%")
        print()

    # 训练曲线（若有 train_history.json）
    history_path = out_dir / "train_history.json"
    train_accs, val_file_accs = [], []
    if history_path.exists():
        try:
            with open(history_path, "r", encoding="utf-8") as f:
                hist = json.load(f)
            train_accs = hist.get("train_accs", [])
            val_file_accs = hist.get("val_file_accs", [])
        except Exception:
            pass

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    if train_accs and val_file_accs:
        plt.plot(train_accs, label="Train Acc")
        plt.plot(val_file_accs, label="Val(file) Acc")
    else:
        plt.text(0.5, 0.5, "无 train_history.json", ha="center", va="center")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Accuracy Curve (离线评估，best.pt)")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.hist(ent_known, bins=30, alpha=0.6, label="Known(Test)")
    if len(ent_unknown) > 0:
        plt.hist(ent_unknown, bins=30, alpha=0.6, label="Unknown(OOD)")
    plt.axvline(ood_threshold, linestyle="--", label=f"Thr={ood_threshold:.3f}")
    plt.xlabel("Entropy")
    plt.ylabel("Frequency")
    plt.title("Uncertainty (Entropy)")
    plt.legend()
    plt.tight_layout()
    fig_path = out_dir / "plots.png"
    plt.savefig(fig_path, dpi=150)
    print("Saved plot to:", fig_path)
    plt.close()

    cm = confusion_matrix(all_labels_test, all_preds_test)
    print("Confusion matrix (window-level):\n", cm)

    if len(last_prob_list) > 0:
        file_acc, cm_file = file_level_acc_from_windows(last_prob_list, last_labels_test, last_file_id_list)
        print(f"\n[File-level] Known Test Acc = {file_acc * 100:.2f}% (mean prob per file)")
        print("[File-level] Confusion matrix:\n", cm_file)

        plt.figure(figsize=(8, 7))
        plt.imshow(cm_file, interpolation="nearest")
        plt.title("Confusion Matrix (File-level Known Test)")
        plt.xticks(range(len(KNOWN_LABELS)), KNOWN_LABELS, rotation=45, ha="right")
        plt.yticks(range(len(KNOWN_LABELS)), KNOWN_LABELS)
        plt.colorbar()
        plt.tight_layout()
        plt.savefig(out_dir / "confusion_matrix_filelevel.png", dpi=150)
        plt.close()
        print("Saved file-level confusion matrix to:", out_dir / "confusion_matrix_filelevel.png")

    print("\n[EvalOnly] 离线评估完成.")


if __name__ == "__main__":
    main()
