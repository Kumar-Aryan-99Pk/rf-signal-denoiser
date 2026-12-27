"""
Run this helper script in Kaggle (with dataset-gen attached) to export real
Bursty 13k wb_test captures into assets/demo_samples.npz for the Streamlit UI.
"""
import os
import glob
import numpy as np
from torchsig.datasets.datasets import StaticTorchSigDataset
from dataset_prep import FastRAMWidebandDataset

SAMPLE_IDS = [108, 106, 0, 1, 2, 12]  # Diverse multi-emitter & overlapping captures

wb_test_matches = glob.glob("/kaggle/input/**/wb_test", recursive=True)
assert wb_test_matches, "Attach dataset-gen notebook/dataset first!"
raw_test = StaticTorchSigDataset(root=wb_test_matches[0])
test_ds = FastRAMWidebandDataset(raw_test, desc="Exporting demo captures")

iq_list, mask_list, names = [], [], []
for idx in SAMPLE_IDS:
    item = test_ds[idx]
    iq_list.append(item["iq_clean"].numpy().astype(np.complex64))
    mask_list.append(item["y_mask"].numpy().astype(np.float32))
    names.append(f"wb_test Capture #{idx}")

os.makedirs("assets", exist_ok=True)
np.savez_compressed(
    "assets/demo_samples.npz",
    iq_clean=np.stack(iq_list, axis=0),
    y_mask=np.stack(mask_list, axis=0),
    names=np.array(names),
)
print(f"Exported {len(SAMPLE_IDS)} real wb_test captures -> assets/demo_samples.npz")
