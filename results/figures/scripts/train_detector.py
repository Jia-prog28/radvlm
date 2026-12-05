"""Train the DenseNet-121 detector on NIH ChestX-ray14 (14 labels).
Smoke test: python scripts/train_detector.py --nih-root <root> --subset 2000 --epochs 1"""
import argparse, os, sys, time
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from radvlm.data.datasets import NIHDataset, build_image_index, get_transforms
from radvlm.data.nih import LABELS
from radvlm.detector.model import build_densenet121
from radvlm.eval.metrics import macro, per_class_auroc, pos_weights
from radvlm.utils.seed import set_seed

ap = argparse.ArgumentParser()
ap.add_argument("--nih-root", required=True); ap.add_argument("--splits", default="data/splits")
ap.add_argument("--epochs", type=int, default=1); ap.add_argument("--subset", type=int, default=0, help="0 = all training images")
ap.add_argument("--batch-size", type=int, default=32); ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--workers", type=int, default=4); ap.add_argument("--size", type=int, default=224)
ap.add_argument("--max-pos-weight", type=float, default=50.0); ap.add_argument("--out", default="checkpoints/detector")
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args(); set_seed(a.seed)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); amp = dev.type == "cuda"
print("device:", dev, torch.cuda.get_device_name(0) if amp else "(NO GPU: this will be very slow)")

t0 = time.time(); index = build_image_index(a.nih_root); print(f"indexed {len(index)} images in {time.time() - t0:.0f}s")
tr = NIHDataset(f"{a.splits}/nih_train.csv", index, get_transforms(True, a.size))
va = NIHDataset(f"{a.splits}/nih_val.csv", index, get_transforms(False, a.size))
n_full = len(tr)
pw = torch.tensor(pos_weights(tr.df[LABELS].values, a.max_pos_weight), dtype=torch.float32, device=dev)
if a.subset:
    rng = np.random.RandomState(a.seed)
    tr = Subset(tr, rng.choice(len(tr), min(a.subset, len(tr)), replace=False))
    va = Subset(va, rng.choice(len(va), min(max(a.subset // 4, 500), len(va)), replace=False))
kw = dict(num_workers=a.workers, pin_memory=amp, persistent_workers=a.workers > 0)
tl = DataLoader(tr, batch_size=a.batch_size, shuffle=True, drop_last=True, **kw)
vl = DataLoader(va, batch_size=a.batch_size * 2, shuffle=False, **kw)
print(f"train {len(tr)} | val {len(va)} | pos_weight min/max {pw.min().item():.1f}/{pw.max().item():.1f}")

model = build_densenet121().to(dev)
loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-5)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(a.epochs, 1))
scaler = torch.amp.GradScaler("cuda", enabled=amp)
os.makedirs(a.out, exist_ok=True); os.makedirs("results/tables", exist_ok=True)
log, best = [], -1.0
for ep in range(1, a.epochs + 1):
    model.train(); t1 = time.time(); run = 0.0
    for b in tqdm(tl, desc=f"epoch {ep} train"):
        x, y = b["image"].to(dev, non_blocking=True), b["labels"].to(dev, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
            loss = loss_fn(model(x), y)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); run += loss.item()
    sched.step(); t_train = time.time() - t1
    model.eval(); P, Y = [], []
    with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
        for b in tqdm(vl, desc=f"epoch {ep} val"):
            P.append(torch.sigmoid(model(b["image"].to(dev, non_blocking=True)).float()).cpu().numpy()); Y.append(b["labels"].numpy())
    aucs = per_class_auroc(np.concatenate(Y), np.concatenate(P), LABELS); m = macro(aucs)
    print(f"\nepoch {ep}: train_loss {run / len(tl):.4f} | val macro AUROC {m:.4f} | train {t_train:.0f}s")
    print(pd.Series(aucs).round(3).to_string())
    print(f"Rough time for one FULL training epoch ({n_full} images): {n_full * t_train / (len(tl) * a.batch_size) / 60:.0f} min")
    log.append({"epoch": ep, "train_loss": run / len(tl), "val_macro_auroc": m, "train_seconds": t_train})
    if m == m and m > best:
        best = m
        torch.save({"model": model.state_dict(), "labels": LABELS, "epoch": ep, "val_macro_auroc": m, "size": a.size}, f"{a.out}/best.pt")
        pd.Series(aucs).to_csv("results/tables/detector_val_auroc.csv", header=["auroc"])
pd.DataFrame(log).to_csv("results/tables/detector_log.csv", index=False)
print("done. best val macro AUROC:", round(best, 4))
