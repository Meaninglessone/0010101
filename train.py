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
    TEST_SIZE, VAL_SIZE,
    AUTO_RESUME, STRICT_RESUME_CHECK, DETERMINISTIC_TRAINING,
    IMBALANCE_STRATEGY,
)

from data import load_and_preprocess_data, zscore_train_test, get_all_labels
from models import BayesianFaultDiagnosisNet, elbo_loss, mc_predict


def augment_batch(x, noise_std=0.02, scale_std=0.05, drop_prob=0.02):
    if noise_std > 0:
        x = x + torch.randn_like(x) * noise_std
    if scale_std > 0:
        scale = 1.0 + torch.randn(x.size(0), 1, 1, 1, device=x.device) * scale_std
        x = x * scale
    if drop_prob > 0:
        mask = (torch.rand_like(x) > drop_prob).float()
        x = x * mask
    return x


def to_torch_X(X):
    # (B,50,96,1) -> (B,1,50,96)
    X = np.transpose(X, (0, 3, 1, 2))
    return torch.tensor(X, dtype=torch.float32)


def _move_optimizer_to_device(optimizer, device):
    # 断点续训时，optimizer state 里的 tensor 需要搬到 GPU
    for state in optimizer.state.values():
        for k, v in state.items():
            if torch.is_tensor(v):
                state[k] = v.to(device)


def save_checkpoint(path, epoch, model, optimizer, best_acc, history, extra=None):
    ckpt = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "best_known_test_acc": float(best_acc),
        "history": history,
        "extra": extra or {},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, path)


def load_checkpoint_if_exists(path, model, optimizer, device):
    if not path.exists():
        return 0, -1.0, {"train_accs": [], "test_accs": []}, {}

    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["optimizer_state"])
    _move_optimizer_to_device(optimizer, device)

    start_epoch = int(ckpt.get("epoch", -1)) + 1
    best_acc = float(ckpt.get("best_known_test_acc", -1.0))
    history = ckpt.get("history", {"train_accs": [], "test_accs": []})
    extra = ckpt.get("extra", {})

    print(f"[Resume] Loaded {path} | start_epoch={start_epoch} | best_known_test_acc={best_acc:.4f}")
    return start_epoch, best_acc, history, extra




def set_determinism(seed: int, deterministic: bool = True):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def build_run_signature(root, run_seed):
    return {
        "root": str(root),
        "known_labels": list(KNOWN_LABELS),
        "window_size": int(WINDOW_SIZE),
        "stride": int(STRIDE),
        "max_rows": int(MAX_ROWS),
        "test_size": float(TEST_SIZE),
        "val_size": float(VAL_SIZE),
        "seed": int(run_seed),
        "model": "BayesianFaultDiagnosisNet",
    }


def _signatures_match(curr, old):
    if not old:
        return False, ["missing:signature"]
    diffs = []
    for k, v in curr.items():
        if old.get(k) != v:
            diffs.append(f"{k}: {old.get(k)} != {v}")
    return len(diffs) == 0, diffs

def file_level_acc_from_windows(prob_list, labels_test, file_id_list):
    """
    文件级：同一文件的窗口概率取平均，再 argmax
    """
    probs_test_np = np.asarray(prob_list, dtype=np.float32)   # (Nwin, C)
    y_test_np = np.asarray(labels_test, dtype=np.int64)       # (Nwin,)
    fids_np = np.asarray(file_id_list, dtype=np.int64)        # (Nwin,)

    unique_fids = np.unique(fids_np)
    if unique_fids.size == 0:
        return 0.0, np.zeros((0, 0), dtype=np.int64)
    file_true, file_pred = [], []

    for fid in unique_fids:
        idx = np.where(fids_np == fid)[0]
        p_mean = probs_test_np[idx].mean(axis=0)
        pred = int(p_mean.argmax())
        true = int(np.bincount(y_test_np[idx]).argmax())
        file_true.append(true)
        file_pred.append(pred)

    file_true = np.array(file_true, dtype=np.int64)
    file_pred = np.array(file_pred, dtype=np.int64)

    return accuracy_score(file_true, file_pred), confusion_matrix(file_true, file_pred)


def main():
    ROOT = default_root_project_data()
    # ROOT = Path(r"E:\NuclearPowerPlantAccidentData-main")
    print("ROOT =", ROOT)

    # 输出目录与 ckpt
    out_dir = Path(__file__).resolve().parents[1] / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    last_path = out_dir / "last.pt"
    best_path = out_dir / "best.pt"

    seeds_to_run = MULTI_RUN_SEEDS if MULTI_RUN_SEEDS else [SEED]
    multi_results = []
    if len(seeds_to_run) > 1:
        if last_path.exists():
            last_path.unlink()
        if best_path.exists():
            best_path.unlink()
        print(f"[MultiRun] 将使用 seeds {seeds_to_run} 各跑一轮，最后输出 Test(file) mean±std")

    for run_idx, run_seed in enumerate(seeds_to_run):
        if run_idx > 0:
            if last_path.exists():
                last_path.unlink()
            if best_path.exists():
                best_path.unlink()
            print(f"\n{'='*60}\n[MultiRun] seed = {run_seed}\n{'='*60}")
        set_determinism(run_seed, deterministic=DETERMINISTIC_TRAINING)
        run_best_acc = 0.0

        # Known / Unknown
        all_labels = get_all_labels(ROOT)
        unknown_labels = [x for x in all_labels if x not in KNOWN_LABELS]
        if run_idx == 0:
            print("Known:", KNOWN_LABELS)
            print("Unknown(OOD):", unknown_labels)

        # Load Known：文件级 train/val/test（避免同文件泄漏）
        X_train, y_train, X_val, y_val, X_test, y_test, label_mapping, class_names, meta = load_and_preprocess_data(
            ROOT, KNOWN_LABELS,
            window_size=WINDOW_SIZE, stride=STRIDE, max_rows=MAX_ROWS,
            test_size=TEST_SIZE, val_size=VAL_SIZE, seed=run_seed,
            canonical_cols=None,
            return_file_ids=True,
            return_val=True,
        )
        test_file_ids = meta["test_file_ids"]
        val_file_ids = meta["val_file_ids"]
        canonical_cols = meta["canonical_cols"]

        # 标准化（只用 train 拟合），并应用到 val/test/unknown
        X_train, X_test, z_mean, z_std = zscore_train_test(X_train, X_test)
        X_val = (X_val - z_mean) / z_std

        # Load Unknown（用于 OOD）：强制对齐到 Known 的 canonical_cols ✅
        X_unknown = None
        y_unknown = None
        multi_file_ood_class_ids = []
        single_file_ood_classes = []
        if len(unknown_labels) > 0:
            Xu_tr, yu_tr, Xu_val, yu_val, Xu_te, yu_te, _, _ = load_and_preprocess_data(
                ROOT, unknown_labels,
                window_size=WINDOW_SIZE, stride=STRIDE, max_rows=MAX_ROWS,
                test_size=0.5, val_size=0.0, seed=run_seed,
                canonical_cols=canonical_cols,
                return_val=True,
            )
            X_unknown = np.concatenate([Xu_tr, Xu_te], axis=0)
            y_unknown = np.concatenate([yu_tr, yu_te], axis=0)  # OOD 类 id，用于区分多文件/单文件
            X_unknown = (X_unknown - z_mean) / z_std
            op_dir = ROOT / "Operation_csv_data"
            ood_file_counts = {lab: len(list((op_dir / lab).glob("*.csv"))) for lab in unknown_labels if (op_dir / lab).exists()}
            multi_file_ood_class_ids = [i for i, lab in enumerate(unknown_labels) if ood_file_counts.get(lab, 0) >= 2]
            single_file_ood_classes = [lab for lab in unknown_labels if ood_file_counts.get(lab, 0) < 2]

        # Torch tensors
        X_train_t, y_train_t = to_torch_X(X_train), torch.tensor(y_train, dtype=torch.long)
        X_val_t,   y_val_t   = to_torch_X(X_val),   torch.tensor(y_val,   dtype=torch.long)
        X_test_t,  y_test_t  = to_torch_X(X_test),  torch.tensor(y_test,  dtype=torch.long)

        # DataLoaders（类别不平衡策略可配置）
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

        val_loader   = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=64, shuffle=False)
        test_loader  = DataLoader(TensorDataset(X_test_t, y_test_t), batch_size=64, shuffle=False)

        unknown_loader = None
        if X_unknown is not None and len(X_unknown) > 0:
            X_unk_t = to_torch_X(X_unknown)
            unk_dummy = torch.zeros(X_unk_t.size(0), dtype=torch.long)
            unknown_loader = DataLoader(TensorDataset(X_unk_t, unk_dummy), batch_size=64, shuffle=False)

        # Model
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print("device =", device)

        model = BayesianFaultDiagnosisNet(num_classes=len(KNOWN_LABELS)).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=LR_SCHED_FACTOR, patience=LR_SCHED_PATIENCE, min_lr=5e-5
        )

        kl_weight = 1.0 / X_train_t.shape[0]
        print("kl_weight =", kl_weight)

        # 易混类（LOCA/LOCAC）与少文件类（如 SLBOC）loss 权重；可选：按训练集文件数逆频率
        train_fids = meta["train_file_ids"]
        n_classes = len(KNOWN_LABELS)
        if use_loss_weights and USE_FILE_COUNT_CLASS_WEIGHTS:
            # 按文件统计每类数量，逆频率（sqrt 平滑）再归一化到均值 1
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
        print("imbalance_strategy=", IMBALANCE_STRATEGY, "| file_count_weights=", USE_FILE_COUNT_CLASS_WEIGHTS)

        # ========= 断点续训：按配置决定是否启用，并校验签名 =========
        run_signature = build_run_signature(ROOT, run_seed)
        if AUTO_RESUME:
            start_epoch, best_known_test_acc, history, extra = load_checkpoint_if_exists(
                last_path, model, optimizer, device
            )
            old_sig = extra.get("run_signature", {})
            same, diffs = _signatures_match(run_signature, old_sig)
            if start_epoch > 0 and STRICT_RESUME_CHECK and (not same):
                raise RuntimeError("[ResumeCheck] last.pt 与当前配置不一致，拒绝续训: " + " | ".join(diffs))
        else:
            start_epoch, best_known_test_acc, history, extra = 0, -1.0, {"train_accs": [], "test_accs": [], "val_file_accs": []}, {}
            print("[Resume] AUTO_RESUME=False，忽略已有 last.pt，从头训练")
        train_accs = history.get("train_accs", [])
        test_accs = history.get("test_accs", [])
        val_file_accs = history.get("val_file_accs", [])
        best_val_file_acc = extra.get("best_val_file_acc", float(best_known_test_acc))
        best_val_file_acc = max(best_val_file_acc, best_known_test_acc)  # 兼容旧 ckpt
        no_improve_epochs = 0

        # 为了 OOD/文件级评估与画图
        all_entropies = []
        all_preds_test, all_labels_test = [], []
        last_prob_list, last_labels_test, last_file_id_list = [], [], []

        # ========= 训练循环 =========
        try:
            for epoch in range(start_epoch, EPOCHS):
                # 学习率 warmup：前 LR_WARMUP_EPOCHS 轮线性从 0 升到 LR，之后由 ReduceLROnPlateau 接管
                if epoch < LR_WARMUP_EPOCHS:
                    warmup_lr = LR * (epoch + 1) / max(1, LR_WARMUP_EPOCHS)
                    for g in optimizer.param_groups:
                        g["lr"] = warmup_lr

                model.train()
                preds_all, labels_all = [], []

                for xb, yb in train_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    xb = augment_batch(xb, NOISE_STD, SCALE_STD, DROP_PROB)

                    optimizer.zero_grad()
                    outputs_list = [model(xb) for _ in range(NUM_TRAIN_SAMPLES)]

                    # ===== KL warm-up =====
                    warmup_ratio = min(1.0, (epoch + 1) / max(1, KL_WARMUP_EPOCHS))
                    beta = KL_BETA * warmup_ratio
                    effective_kl = kl_weight * beta

                    loss = elbo_loss(
                        model,
                        outputs_list,
                        yb,
                        kl_weight=effective_kl,
                        label_smoothing=LABEL_SMOOTHING,
                        weight=class_weights,
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()

                    preds = torch.stack(outputs_list).mean(dim=0).argmax(dim=1)
                    preds_all.extend(preds.detach().cpu().numpy())
                    labels_all.extend(yb.detach().cpu().numpy())

                train_acc = accuracy_score(labels_all, preds_all)
                train_accs.append(train_acc)

                # ===== 验证集文件级准确率（用于学习率调度与早停）=====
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
                # 可选：用窗口级 Val 做调度/早停（样本量=窗口数，方差更小）；best.pt 仍按 Test(file) 选
                if USE_VAL_WINDOW_ACC_FOR_SCHEDULER:
                    val_win_preds = np.array(val_prob_list).argmax(axis=1)
                    val_win_acc = accuracy_score(val_labels_list, val_win_preds)
                    metric_for_sched = float(val_win_acc)
                else:
                    metric_for_sched = float(np.mean(val_file_accs[-VAL_SMOOTH_WINDOW:])) if len(val_file_accs) >= 1 else val_file_acc
                smoothed_val = float(np.mean(val_file_accs[-VAL_SMOOTH_WINDOW:])) if len(val_file_accs) >= 1 else val_file_acc
                if epoch >= LR_WARMUP_EPOCHS:
                    scheduler.step(metric_for_sched)

                if metric_for_sched > best_val_file_acc:
                    best_val_file_acc = metric_for_sched
                    best_known_test_acc = best_val_file_acc  # 与 Val 一致，用于 checkpoint 存储
                    no_improve_epochs = 0
                    # best.pt 仅由 Val 决定，避免 Test 污染评估协议
                    save_checkpoint(
                        best_path, epoch, model, optimizer, best_known_test_acc,
                        history={"train_accs": train_accs, "test_accs": test_accs, "val_file_accs": val_file_accs},
                        extra={"z_mean": z_mean, "z_std": z_std, "best_val_file_acc": best_val_file_acc, "run_signature": run_signature}
                    )
                    print(f"  [Saved] best.pt (Val_metric={best_val_file_acc * 100:.2f}%)")
                else:
                    no_improve_epochs += 1

                # 训练时只看 train + val，不跑 Test（省时 + 防人眼调参泄漏）；Test 仅最后评一次
                print(f"Epoch {epoch + 1}/{EPOCHS} | Train={train_acc * 100:.2f}% | Val(file)={val_file_acc * 100:.2f}%")

                history_path = out_dir / "train_history.json"
                try:
                    with open(history_path, "w", encoding="utf-8") as f:
                        json.dump({
                            "epochs": len(train_accs),
                            "train_accs": [round(a, 6) for a in train_accs],
                            "val_file_accs": [round(a, 6) for a in val_file_accs],
                            "best_val_metric": float(best_known_test_acc),
                        }, f, indent=2)
                except Exception:
                    pass

                if no_improve_epochs >= EARLY_STOP_PATIENCE:
                    print(f"[EarlyStop] 平滑 Val(file) 连续 {EARLY_STOP_PATIENCE} 轮未提升，停止训练")
                    break

                if (epoch + 1) % 10 == 0:
                    save_checkpoint(
                        last_path, epoch, model, optimizer, best_known_test_acc,
                        history={"train_accs": train_accs, "test_accs": test_accs, "val_file_accs": val_file_accs},
                        extra={"z_mean": z_mean, "z_std": z_std, "best_val_file_acc": best_val_file_acc, "run_signature": run_signature}
                    )
                    print(f"[Saved] last.pt at epoch {epoch+1} -> {last_path}")

        except KeyboardInterrupt:
            print("\n[Interrupted] KeyboardInterrupt. Saving last.pt before exit...")
            save_checkpoint(
                last_path, epoch, model, optimizer, best_known_test_acc,
                history={"train_accs": train_accs, "test_accs": test_accs, "val_file_accs": locals().get("val_file_accs", [])},
                extra={"z_mean": z_mean, "z_std": z_std, "best_val_file_acc": locals().get("best_val_file_acc", -1.0), "run_signature": run_signature}
            )
            print(f"[Saved] last.pt -> {last_path}")
            return
        except Exception as e:
            print(f"\n[Error] {type(e).__name__}: {e}\nSaving last.pt before raising...")
            safe_epoch = locals().get("epoch", start_epoch - 1)
            save_checkpoint(
                last_path, safe_epoch, model, optimizer, best_known_test_acc,
                history={"train_accs": train_accs, "test_accs": test_accs, "val_file_accs": locals().get("val_file_accs", [])},
                extra={"z_mean": z_mean, "z_std": z_std, "best_val_file_acc": locals().get("best_val_file_acc", -1.0), "run_signature": run_signature}
            )
            print(f"[Saved] last.pt -> {last_path}")
            raise

        # 训练正常结束也补存一次 last.pt
        save_checkpoint(
            last_path, EPOCHS - 1, model, optimizer, best_known_test_acc,
            history={"train_accs": train_accs, "test_accs": test_accs, "val_file_accs": val_file_accs},
            extra={"z_mean": z_mean, "z_std": z_std, "best_val_file_acc": best_val_file_acc, "run_signature": run_signature}
        )
        print(f"[Saved] last.pt at end -> {last_path}")

        # =========================
        # 用 best.pt 做最终评估与画图
        # =========================
        if best_path.exists():
            try:
                ckpt_best = torch.load(best_path, map_location=device, weights_only=False)
            except TypeError:
                ckpt_best = torch.load(best_path, map_location=device)
            model.load_state_dict(ckpt_best["model_state"])
            best_acc_report = float(ckpt_best.get("best_known_test_acc", 0))
            run_best_acc = best_acc_report
            print(f"[Eval] Loaded best.pt (由 Val 选出). 下面 Test 仅评一次，未参与模型选择.")

        model.eval()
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
            print("[OOD] MI 更偏认知不确定性；阈值可按业务（如 Known 误拒<1%）做 trade-off 曲线，勿仅用 q=0.95")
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
                    print(f"OOD AUROC(ent)= {auroc_ent_m:.4f} | AUROC(1-mp)= {auroc_mp_m:.4f} | AUROC(MI)= {auroc_mi_m:.4f}  [主指标，仅多文件类]")
            if single_file_ood_classes:
                print(f"[OOD] 单文件类（仅作定性）: {single_file_ood_classes}")
            print(f"Known accept = {known_accept*100:.2f}% | Unknown reject(ent) = {unk_reject*100:.2f}% | Unknown reject(1-mp) = {unk_reject_mp*100:.2f}%")

        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.plot(train_accs, label="Train Acc")
        plt.plot(val_file_accs, label="Val(file) Acc")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.title("Accuracy Curve (Test 仅最后评一次，无逐轮曲线)")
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
            run_best_acc = float(file_acc)  # 多轮时用最终 Test(file) 作为报告值
            print(f"\n[File-level] Known Test Acc = {file_acc * 100:.2f}% (mean prob per file，仅此一次未参与选模)")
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

        if len(seeds_to_run) > 1:
            multi_results.append(run_best_acc)

    if len(seeds_to_run) > 1 and multi_results:
        arr = np.array(multi_results)
        print(f"\n[MultiRun] Best Test(file) over seeds: {[f'{x*100:.2f}%' for x in multi_results]}")
        print(f"[MultiRun] Mean ± Std = {arr.mean()*100:.2f}% ± {arr.std()*100:.2f}%")


if __name__ == "__main__":
    main()
