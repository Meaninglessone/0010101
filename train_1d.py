"""
1D 时序分支训练脚本：传感器当 channel，(B, num_sensors, T)，只沿时间 1D 卷积。
与 train.py 同协议：best.pt 由 Val 决定，Test 仅最后评一次；输出到 runs_1d/。
"""
import json
import numpy as np
import torch
from pathlib import Path
import matplotlib.pyplot as plt

# 支持中文显示，避免 "Glyph ... missing from font(s) DejaVu Sans" 警告
try:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
except Exception:
    pass

from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler

from config import (
    KNOWN_LABELS, WINDOW_SIZE, STRIDE, MAX_ROWS,
    EPOCHS, BATCH_SIZE, LR, WEIGHT_DECAY,
    NUM_TRAIN_SAMPLES, NUM_TEST_SAMPLES,
    NOISE_STD, SCALE_STD, DROP_PROB,
    OOD_QUANTILE, default_root_project_data,
    KL_WARMUP_EPOCHS, KL_BETA, LABEL_SMOOTHING,
    EARLY_STOP_PATIENCE, LR_SCHED_PATIENCE, LR_SCHED_FACTOR,
    LR_WARMUP_EPOCHS,
    CLASS_WEIGHT_HARD, HARD_CLASS_IDS,
    MINORITY_CLASS_IDS, MINORITY_CLASS_WEIGHT,
    USE_FILE_COUNT_CLASS_WEIGHTS,
    VAL_SMOOTH_WINDOW, MULTI_RUN_SEEDS, SEED,
    USE_VAL_WINDOW_ACC_FOR_SCHEDULER,
    TEST_SIZE, VAL_SIZE, DETERMINISTIC_TRAINING, IMBALANCE_STRATEGY,
)

from data import load_and_preprocess_data, zscore_train_test, get_all_labels
from models_1d import BayesianFaultDiagnosisNet1D, elbo_loss, mc_predict
from train import (
    save_checkpoint, load_checkpoint_if_exists,
    file_level_acc_from_windows, set_determinism,
)


def augment_batch_1d(x, noise_std=0.02, scale_std=0.05, drop_prob=0.02):
    """(B, C, T) 上做噪声/缩放/随机置零。"""
    if noise_std > 0:
        x = x + torch.randn_like(x) * noise_std
    if scale_std > 0:
        scale = 1.0 + torch.randn(x.size(0), 1, 1, device=x.device) * scale_std
        x = x * scale
    if drop_prob > 0:
        mask = (torch.rand_like(x) > drop_prob).float()
        x = x * mask
    return x


def to_torch_X_1d(X):
    """(N, T, F, 1) -> (N, F, T)，传感器当 channel。"""
    X = np.squeeze(X, axis=-1)   # (N, T, F)
    X = np.transpose(X, (0, 2, 1))  # (N, F, T)
    return torch.tensor(X, dtype=torch.float32)


def main():
    ROOT = default_root_project_data()
    print("ROOT =", ROOT)
    print("[1D] 传感器当 channel，只沿时间卷积；输出 runs_1d/")

    out_dir = Path(__file__).resolve().parents[1] / "runs_1d"
    out_dir.mkdir(parents=True, exist_ok=True)
    last_path = out_dir / "last.pt"
    best_path = out_dir / "best.pt"

    seeds_to_run = MULTI_RUN_SEEDS if MULTI_RUN_SEEDS else [SEED]
    multi_results = []
    if len(seeds_to_run) > 1:
        for p in (last_path, best_path):
            if p.exists():
                p.unlink()
        print(f"[MultiRun] seeds {seeds_to_run}，最后输出 Test(file) mean±std")

    for run_idx, run_seed in enumerate(seeds_to_run):
        if run_idx > 0:
            for p in (last_path, best_path):
                if p.exists():
                    p.unlink()
            print(f"\n{'='*60}\n[MultiRun] seed = {run_seed}\n{'='*60}")
        set_determinism(run_seed, deterministic=DETERMINISTIC_TRAINING)
        run_best_acc = 0.0

        all_labels = get_all_labels(ROOT)
        unknown_labels = [x for x in all_labels if x not in KNOWN_LABELS]
        if run_idx == 0:
            print("Known:", KNOWN_LABELS)
            print("Unknown(OOD):", unknown_labels)

        X_train, y_train, X_val, y_val, X_test, y_test, label_mapping, class_names, meta = load_and_preprocess_data(
            ROOT, KNOWN_LABELS,
            window_size=WINDOW_SIZE, stride=STRIDE, max_rows=MAX_ROWS,
            test_size=TEST_SIZE, val_size=VAL_SIZE, seed=run_seed,
            canonical_cols=None, return_file_ids=True, return_val=True,
        )
        test_file_ids = meta["test_file_ids"]
        val_file_ids = meta["val_file_ids"]
        canonical_cols = meta["canonical_cols"]
        num_sensors = X_train.shape[2]
        seq_len = X_train.shape[1]
        assert seq_len == WINDOW_SIZE

        X_train, X_test, z_mean, z_std = zscore_train_test(X_train, X_test)
        X_val = (X_val - z_mean) / z_std

        X_unknown = None
        y_unknown = None
        multi_file_ood_class_ids = []
        single_file_ood_classes = []
        if len(unknown_labels) > 0:
            Xu_tr, yu_tr, Xu_val, yu_val, Xu_te, yu_te, _, _ = load_and_preprocess_data(
                ROOT, unknown_labels,
                window_size=WINDOW_SIZE, stride=STRIDE, max_rows=MAX_ROWS,
                test_size=0.5, val_size=0.0, seed=run_seed,
                canonical_cols=canonical_cols, return_val=True,
            )
            X_unknown = np.concatenate([Xu_tr, Xu_te], axis=0)
            y_unknown = np.concatenate([yu_tr, yu_te], axis=0)
            X_unknown = (X_unknown - z_mean) / z_std
            op_dir = ROOT / "Operation_csv_data"
            ood_file_counts = {lab: len(list((op_dir / lab).glob("*.csv"))) for lab in unknown_labels if (op_dir / lab).exists()}
            multi_file_ood_class_ids = [i for i, lab in enumerate(unknown_labels) if ood_file_counts.get(lab, 0) >= 2]
            single_file_ood_classes = [lab for lab in unknown_labels if ood_file_counts.get(lab, 0) < 2]

        X_train_t = to_torch_X_1d(X_train)
        X_val_t = to_torch_X_1d(X_val)
        X_test_t = to_torch_X_1d(X_test)
        y_train_t = torch.tensor(y_train, dtype=torch.long)
        y_val_t = torch.tensor(y_val, dtype=torch.long)
        y_test_t = torch.tensor(y_test, dtype=torch.long)

        train_dataset = TensorDataset(X_train_t, y_train_t)
        class_counts = torch.bincount(y_train_t, minlength=len(KNOWN_LABELS))
        use_sampler = IMBALANCE_STRATEGY in ("sampler", "both")
        use_loss_weights = IMBALANCE_STRATEGY in ("loss", "both")
        if use_sampler:
            sample_weights = (1.0 / (class_counts.float() + 1e-6))[y_train_t]
            sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
            train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler)
        else:
            train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=64, shuffle=False)
        test_loader = DataLoader(TensorDataset(X_test_t, y_test_t), batch_size=64, shuffle=False)

        unknown_loader = None
        if X_unknown is not None and len(X_unknown) > 0:
            X_unk_t = to_torch_X_1d(X_unknown)
            unknown_loader = DataLoader(TensorDataset(X_unk_t, torch.zeros(X_unk_t.size(0), dtype=torch.long)), batch_size=64, shuffle=False)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print("device =", device)

        model = BayesianFaultDiagnosisNet1D(num_classes=len(KNOWN_LABELS), num_sensors=num_sensors, seq_len=seq_len).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=LR_SCHED_FACTOR, patience=LR_SCHED_PATIENCE, min_lr=5e-5)

        kl_weight = 1.0 / X_train_t.shape[0]
        print("kl_weight =", kl_weight)

        n_classes = len(KNOWN_LABELS)
        train_fids = meta["train_file_ids"]
        if use_loss_weights and USE_FILE_COUNT_CLASS_WEIGHTS:
            unique_fids = np.unique(train_fids)
            file_labels = [y_train[np.where(train_fids == fid)[0][0]] for fid in unique_fids]
            file_counts = np.bincount(file_labels, minlength=n_classes).astype(np.float32) + 1e-6
            base = 1.0 / np.sqrt(file_counts)
            base = base / (base.mean() + 1e-8)
            class_weights = torch.tensor(base, dtype=torch.float32, device=device)
        else:
            class_weights = torch.ones(n_classes, dtype=torch.float32, device=device)
        if not use_loss_weights:
            class_weights = None
        if class_weights is not None:
            hard_set = set(HARD_CLASS_IDS)
            for i in HARD_CLASS_IDS:
                if 0 <= i < n_classes:
                    class_weights[i] = class_weights[i].item() * CLASS_WEIGHT_HARD
            for i in MINORITY_CLASS_IDS:
                if 0 <= i < n_classes and i not in hard_set:
                    class_weights[i] = class_weights[i].item() * MINORITY_CLASS_WEIGHT
        print("class_weights: hard", CLASS_WEIGHT_HARD, "at", HARD_CLASS_IDS, "| minority", MINORITY_CLASS_WEIGHT, "at", MINORITY_CLASS_IDS)

        start_epoch, best_known_test_acc, history, extra = load_checkpoint_if_exists(last_path, model, optimizer, device)
        train_accs = history.get("train_accs", [])
        val_file_accs = history.get("val_file_accs", [])
        best_val_file_acc = extra.get("best_val_file_acc", float(best_known_test_acc))
        best_val_file_acc = max(best_val_file_acc, best_known_test_acc)
        no_improve_epochs = 0

        try:
            for epoch in range(start_epoch, EPOCHS):
                if epoch < LR_WARMUP_EPOCHS:
                    warmup_lr = LR * (epoch + 1) / max(1, LR_WARMUP_EPOCHS)
                    for g in optimizer.param_groups:
                        g["lr"] = warmup_lr

                model.train()
                preds_all, labels_all = [], []
                for xb, yb in train_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    xb = augment_batch_1d(xb, NOISE_STD, SCALE_STD, DROP_PROB)
                    optimizer.zero_grad()
                    outputs_list = [model(xb) for _ in range(NUM_TRAIN_SAMPLES)]
                    warmup_ratio = min(1.0, (epoch + 1) / max(1, KL_WARMUP_EPOCHS))
                    beta = KL_BETA * warmup_ratio
                    effective_kl = kl_weight * beta
                    loss = elbo_loss(model, outputs_list, yb, kl_weight=effective_kl, label_smoothing=LABEL_SMOOTHING, weight=class_weights)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    preds = torch.stack(outputs_list).mean(dim=0).argmax(dim=1)
                    preds_all.extend(preds.detach().cpu().numpy())
                    labels_all.extend(yb.detach().cpu().numpy())

                train_acc = accuracy_score(labels_all, preds_all)
                train_accs.append(train_acc)

                model.eval()
                val_prob_list, val_labels_list, val_fid_list = [], [], []
                val_offset = 0
                with torch.no_grad():
                    for xb, yb in val_loader:
                        xb, yb = xb.to(device), yb.to(device)
                        _, mean_prob, _, _ = mc_predict(model, xb, num_samples=NUM_TEST_SAMPLES)
                        bsz = xb.size(0)
                        batch_fids = val_file_ids[val_offset : val_offset + bsz]
                        val_offset += bsz
                        val_prob_list.extend(mean_prob.cpu().numpy())
                        val_labels_list.extend(yb.cpu().numpy())
                        val_fid_list.extend(batch_fids)
                val_file_acc, _ = file_level_acc_from_windows(val_prob_list, val_labels_list, val_fid_list)
                val_file_accs.append(float(val_file_acc))

                if USE_VAL_WINDOW_ACC_FOR_SCHEDULER:
                    val_win_preds = np.array(val_prob_list).argmax(axis=1)
                    metric_for_sched = float(accuracy_score(val_labels_list, val_win_preds))
                else:
                    metric_for_sched = float(np.mean(val_file_accs[-VAL_SMOOTH_WINDOW:])) if len(val_file_accs) >= 1 else val_file_acc
                if epoch >= LR_WARMUP_EPOCHS:
                    scheduler.step(metric_for_sched)

                if metric_for_sched > best_val_file_acc:
                    best_val_file_acc = metric_for_sched
                    best_known_test_acc = best_val_file_acc
                    no_improve_epochs = 0
                    save_checkpoint(
                        best_path, epoch, model, optimizer, best_known_test_acc,
                        history={"train_accs": train_accs, "val_file_accs": val_file_accs},
                        extra={"z_mean": z_mean, "z_std": z_std, "best_val_file_acc": best_val_file_acc}
                    )
                    print(f"  [Saved] best.pt (Val_metric={best_val_file_acc * 100:.2f}%)")
                else:
                    no_improve_epochs += 1

                # 训练时只看 train + val，不跑 Test（与 train.py 一致）
                print(f"Epoch {epoch + 1}/{EPOCHS} | Train={train_acc * 100:.2f}% | Val(file)={val_file_acc * 100:.2f}%")

                try:
                    with open(out_dir / "train_history.json", "w", encoding="utf-8") as f:
                        json.dump({"epochs": len(train_accs), "train_accs": [round(a, 6) for a in train_accs], "val_file_accs": [round(a, 6) for a in val_file_accs], "best_val_metric": float(best_known_test_acc)}, f, indent=2)
                except Exception:
                    pass

                if no_improve_epochs >= EARLY_STOP_PATIENCE:
                    print(f"[EarlyStop] Val 连续 {EARLY_STOP_PATIENCE} 轮未提升")
                    break
                if (epoch + 1) % 10 == 0:
                    save_checkpoint(last_path, epoch, model, optimizer, best_known_test_acc, history={"train_accs": train_accs, "val_file_accs": val_file_accs}, extra={"z_mean": z_mean, "z_std": z_std, "best_val_file_acc": best_val_file_acc})
                    print(f"[Saved] last.pt -> {last_path}")

        except KeyboardInterrupt:
            print("\n[Interrupted] Saving last.pt...")
            save_checkpoint(last_path, epoch, model, optimizer, best_known_test_acc, history={"train_accs": train_accs, "val_file_accs": val_file_accs}, extra={"z_mean": z_mean, "z_std": z_std, "best_val_file_acc": best_val_file_acc})
            print(f"[Saved] last.pt -> {last_path}")
            return
        except Exception as e:
            print(f"\n[Error] {e}\nSaving last.pt...")
            safe_epoch = locals().get("epoch", start_epoch - 1)
            save_checkpoint(last_path, safe_epoch, model, optimizer, best_known_test_acc, history={"train_accs": train_accs, "val_file_accs": val_file_accs}, extra={"z_mean": z_mean, "z_std": z_std, "best_val_file_acc": best_val_file_acc})
            raise

        save_checkpoint(last_path, EPOCHS - 1, model, optimizer, best_known_test_acc, history={"train_accs": train_accs, "val_file_accs": val_file_accs}, extra={"z_mean": z_mean, "z_std": z_std, "best_val_file_acc": best_val_file_acc})
        print(f"[Saved] last.pt at end -> {last_path}")

        # Train/Val 曲线（Test 仅最后评一次，无逐轮曲线）
        plt.figure(figsize=(6, 4))
        plt.plot(train_accs, label="Train Acc")
        plt.plot(val_file_accs, label="Val(file) Acc")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.title("1D 模型 (Test 仅最后评一次)")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(out_dir / "plots.png", dpi=150)
        plt.close()
        print("Saved plot ->", out_dir / "plots.png")

        if best_path.exists():
            try:
                ckpt_best = torch.load(best_path, map_location=device, weights_only=False)
            except TypeError:
                ckpt_best = torch.load(best_path, map_location=device)
            model.load_state_dict(ckpt_best["model_state"])
            print("[Eval] Loaded best.pt (由 Val 选出). Test 仅评一次.")

        model.eval()
        last_prob_list, last_labels_test, last_file_id_list = [], [], []
        all_entropies, all_mi = [], []
        offset = 0
        with torch.no_grad():
            for xb, yb in test_loader:
                xb, yb = xb.to(device), yb.to(device)
                _, mean_prob, entropy, mi = mc_predict(model, xb, num_samples=NUM_TEST_SAMPLES)
                bsz = xb.size(0)
                batch_fids = test_file_ids[offset : offset + bsz]
                offset += bsz
                last_prob_list.extend(mean_prob.cpu().numpy())
                last_labels_test.extend(yb.cpu().numpy())
                last_file_id_list.extend(batch_fids)
                all_entropies.extend(entropy.cpu().numpy())
                all_mi.extend(mi.cpu().numpy())

        if len(last_prob_list) > 0:
            file_acc, cm_file = file_level_acc_from_windows(last_prob_list, last_labels_test, last_file_id_list)
            run_best_acc = float(file_acc)
            print(f"\n[File-level] Known Test Acc = {file_acc * 100:.2f}% (1D 模型，仅此一次)")
            print("[File-level] Confusion matrix:\n", cm_file)
            plt.figure(figsize=(8, 7))
            plt.imshow(cm_file, interpolation="nearest")
            plt.title("Confusion Matrix (1D, File-level)")
            plt.xticks(range(len(KNOWN_LABELS)), KNOWN_LABELS, rotation=45, ha="right")
            plt.yticks(range(len(KNOWN_LABELS)), KNOWN_LABELS)
            plt.colorbar()
            plt.tight_layout()
            plt.savefig(out_dir / "confusion_matrix_filelevel.png", dpi=150)
            plt.close()

        if unknown_loader is not None:
            ent_known = np.array(all_entropies, dtype=np.float32)
            mi_known = np.array(all_mi, dtype=np.float32)
            score_mp_known = 1.0 - np.array([float(np.max(p)) for p in last_prob_list], dtype=np.float32)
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
            mi_unknown = np.array(unk_mi, dtype=np.float32)
            y_ood = np.concatenate([np.zeros(len(ent_known)), np.ones(len(ent_unknown))])
            auroc_ent = roc_auc_score(y_ood, np.concatenate([ent_known, ent_unknown]))
            auroc_mp = roc_auc_score(y_ood, np.concatenate([score_mp_known, score_mp_unknown]))
            auroc_mi = roc_auc_score(y_ood, np.concatenate([mi_known, mi_unknown]))
            print(f"OOD AUROC(entropy) = {auroc_ent:.4f} | AUROC(1-mp) = {auroc_mp:.4f} | AUROC(MI) = {auroc_mi:.4f}  [全部]")
            print("[OOD] MI 更偏认知不确定性；阈值可按业务（如 Known 误拒<1%）做 trade-off 曲线。")
            if y_unknown is not None and len(multi_file_ood_class_ids) > 0:
                mask = np.isin(y_unknown, multi_file_ood_class_ids)
                n_multi = int(mask.sum())
                if n_multi >= 1 and (len(ent_known) + n_multi) >= 2:
                    y_ood_m = np.concatenate([np.zeros(len(ent_known)), np.ones(n_multi)])
                    auroc_ent_m = roc_auc_score(y_ood_m, np.concatenate([ent_known, ent_unknown[mask]]))
                    auroc_mp_m = roc_auc_score(y_ood_m, np.concatenate([score_mp_known, score_mp_unknown[mask]]))
                    auroc_mi_m = roc_auc_score(y_ood_m, np.concatenate([mi_known, mi_unknown[mask]]))
                    print(f"OOD AUROC(ent)= {auroc_ent_m:.4f} | AUROC(1-mp)= {auroc_mp_m:.4f} | AUROC(MI)= {auroc_mi_m:.4f}  [主指标，仅多文件类]")
            if single_file_ood_classes:
                print(f"[OOD] 单文件类（定性）: {single_file_ood_classes}")

        if len(seeds_to_run) > 1:
            multi_results.append(run_best_acc)

    if len(seeds_to_run) > 1 and multi_results:
        arr = np.array(multi_results)
        print(f"\n[MultiRun] Test(file): {[f'{x*100:.2f}%' for x in multi_results]}")
        print(f"[MultiRun] Mean ± Std = {arr.mean()*100:.2f}% ± {arr.std()*100:.2f}%")


if __name__ == "__main__":
    main()
