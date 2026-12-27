# Complex-Valued Cognitive RF Workbench (UI Demonstrator)

Interactive SDR-style Streamlit web application showcasing our IEEE research project:
- **Study A (Narrowband AMC):** `RFFusionAMC` (`CV_AC` vs. `RV_AC`) on RadioML 2018.01A with SNR-adaptive IQ/STFT gating and Complex BatchNorm folding.
- **Study B (Wideband Multi-Task Sensing):** 6-model parameter-matched comparison (~1.85–1.90M params) on Bursty 13k culminating in **`CV_MuSeRFNet`** (+14.06 dB ΔSNR, 0.656 Seg Dice, 0.787 Det Dice, 0.838 Cls F1, 0.99% pure-noise false alarms).

## Quick Start (3 Steps)

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app runs **immediately out of the box** in **Calibrated Preview Mode** with built-in multi-emitter captures, benchmark CSVs, and voice audio.

## Enabling Live Trained PyTorch Weights

1. Drop your trained `.pt` files from Kaggle into `checkpoints/`:
   - `best_cv_muserfnet_4cls_13k.pt` (Flagship M6)
   - `best_cvmusenet_2d_4cls_13k.pt` (M5)
   - `best_real_rfnet_4cls_13k.pt` (M4)
   - `best_cv_rfnet_4cls_13k_cgelu.pt` (M3)
   - `best_cv_rfnet_4cls_13k_logsnr.pt` (M2)
   - `best_cv_rfnet_4cls_13k_ft.pt` (M1)
2. *(Optional)* Run `export_kaggle_samples.py` on Kaggle and copy the generated `demo_samples.npz` into `assets/` to replace the built-in synthetic multi-emitter captures with exact `wb_test` captures.
3. Restart `streamlit run app.py` — the header badge automatically turns green (`● LIVE WEIGHTS`).

## Included Uploadable Sample Files (`samples/`)
- `samples/sample_voice_rf.wav` — Upload in **Tab 1 (Voice-over-RF Denoiser)** to hear live FM/AM RF noise cleanup.
- `samples/sample_wideband_iq.npy` & `samples/sample_wideband_iq.csv` — Upload in **Tab 2 (Wideband Spectrum Lab)** to test custom 16,384-sample complex I/Q wideband sensing.

## Free Deployment (Hugging Face Spaces)
Create a new **Streamlit Space** on Hugging Face Spaces, upload this folder's files (plus your `best_cv_muserfnet_4cls_13k.pt` checkpoint via Git LFS), and it will deploy live on CPU with zero code changes.
