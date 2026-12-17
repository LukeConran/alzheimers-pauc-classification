"""Score one fold's best model (from train.py) on that fold's test split.
Writes test_predictions.csv (one row per subject, with phase/field/late_conv/reverted for later analysis)
and test_metrics.json into the run dir. Run from experiments/:
  python -m evaluation.evaluate --test_json .../fold0_test.json --image_dir .../mri_128cube_1p5mm --run_dir .../fold0"""
import argparse, json, os
import pandas as pd, torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
from models.build_model import generate_model
from datasets.mri_dataset import MRIDataset, LABEL_MAP
from training.train import tpr_pauc_score, NUM_SEG_CLASSES

p = argparse.ArgumentParser()
p.add_argument("--test_json", required=True)
p.add_argument("--image_dir", required=True)
p.add_argument("--run_dir", required=True, help="train.py --output_dir for this fold")
p.add_argument("--model_name", default="resnet10")
p.add_argument("--batch_size", type=int, default=8)
p.add_argument("--min_tpr", type=float, default=0.8)
a = p.parse_args()

ckpt = [f for f in os.listdir(a.run_dir) if f.startswith(f"best_model_{a.model_name}_")]
assert len(ckpt) == 1, f"expected one best model in {a.run_dir}, found {ckpt}"
model, _ = generate_model(model_name=a.model_name, num_seg_classes=NUM_SEG_CLASSES, phase="test")
model.load_state_dict(torch.load(os.path.join(a.run_dir, ckpt[0]), map_location="cuda"))
model.eval()

ds = MRIDataset(json_path=a.test_json, image_dir=a.image_dir)
scores, idxs = [], []
with torch.no_grad():
    for images, _, idx in DataLoader(ds, batch_size=a.batch_size, num_workers=int(os.environ.get("SLURM_CPUS_PER_TASK", 4))):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(images.cuda(non_blocking=True)).squeeze(1)
        scores.append(torch.sigmoid(logits.float()).cpu())
        idxs.append(idx)

pred = pd.DataFrame([ds.data[i] for i in torch.cat(idxs).tolist()])
pred["score"] = torch.cat(scores).numpy()
y = pred.label.map(LABEL_MAP).to_numpy()
metrics = {"checkpoint": ckpt[0], "n": len(pred), "n_pmci": int(y.sum()), "min_tpr": a.min_tpr,
           "auc": roc_auc_score(y, pred.score), "pauc": tpr_pauc_score(y, pred.score.to_numpy(), a.min_tpr)}
pred.to_csv(os.path.join(a.run_dir, "test_predictions.csv"), index=False)
with open(os.path.join(a.run_dir, "test_metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)
print(f"TEST {a.run_dir}: n={metrics['n']} pMCI={metrics['n_pmci']} AUC={metrics['auc']:.4f} "
      f"pAUC(TPR>={a.min_tpr})={metrics['pauc']:.4f}", flush=True)
