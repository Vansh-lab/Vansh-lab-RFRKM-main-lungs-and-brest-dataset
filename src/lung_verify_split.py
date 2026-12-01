"""Fingerprint test of the Lung split against the notebook. The notebook's image list cannot be compared directly (its os.listdir order came from Kaggle's file system),
so we evaluate the RELEASED teacher (01-best_EfficientNetB0-seed42.pth, trained on the notebook's training part) on OUR test part and compare with the notebook's printed test results:
confusion matrix (TN, FP, FN, TP) = (3462, 14, 1, 1762), test loss 0.012136, AUC 0.999587 (all five numbers copied from notebook 01 cell output, EfficientNetB0).
If our test part is the notebook's test part, these must be reproduced (up to CPU/GPU float noise in loss/AUC). Usage: python src/lung_verify_split.py [listdir|sorted]
Output: results/lung_verify_<order>.json. Heavy (about 5239 images through EfficientNet-B0 on CPU)."""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import numpy as np, torch, torch.nn as nn
from torchvision import transforms, models
from PIL import Image
from sklearn.metrics import confusion_matrix, roc_auc_score
from lung_data import build_index, notebook_split, LUNG_ROOT
order = sys.argv[1] if len(sys.argv) > 1 else "listdir"
NB = dict(tn=3462, fp=14, fn=1, tp=1762, loss=0.012136, auc=0.999587)
CK = f"{ROOT}/data/advanced-lung-cancer-detection-main/advanced-lung-cancer-detection-main/01-best_EfficientNetB0-seed42.pth"
df = build_index(order); s = notebook_split(df)
print("order", order, {k: len(v) for k, v in s.items()}, flush=True)
tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
m = models.efficientnet_b0(weights=None); m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2); m.load_state_dict(torch.load(CK, map_location="cpu")); m.eval()
te = s["test"]; labels = df.label.values[te]; probs, losses, preds = [], [], []; ce = nn.CrossEntropyLoss(reduction="sum"); t0 = time.time()
with torch.no_grad():
    for b in range(0, len(te), 48):
        ii = te[b:b + 48]; x = torch.stack([tf(Image.open(f"{LUNG_ROOT}/{df.path.values[i]}").convert("RGB")) for i in ii]); y = torch.tensor(df.label.values[ii])
        o = m(x); losses.append(ce(o, y).item()); probs += torch.softmax(o, 1)[:, 1].tolist(); preds += o.argmax(1).tolist()
        if (b // 48) % 20 == 0: print(b, len(te), f"{time.time() - t0:.0f}s", flush=True)
tn, fp, fn, tp = confusion_matrix(labels, preds).ravel(); res = dict(order=order, n_test=len(te), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), loss=float(sum(losses) / len(te)), auc=float(roc_auc_score(labels, probs)), seconds=time.time() - t0, notebook=NB)
res["cm_match"] = (res["tn"], res["fp"], res["fn"], res["tp"]) == (NB["tn"], NB["fp"], NB["fn"], NB["tp"]); res["loss_match_1e-4"] = abs(res["loss"] - NB["loss"]) < 1e-4; res["auc_match_1e-4"] = abs(res["auc"] - NB["auc"]) < 1e-4
json.dump(res, open(f"{ROOT}/results/lung_verify_{order}.json", "w"), indent=1); print(json.dumps(res, indent=1))
