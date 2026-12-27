Place your trained PyTorch checkpoints (.pt) in this folder to enable LIVE neural inference.
If a checkpoint is not present, the UI automatically runs in Simulation Preview Mode for that model.

Study B (Wideband 10 MHz, Bursty 13k) Checkpoints:
  - best_cv_muserfnet_4cls_13k.pt       (M6: CV_MuSeRFNet Flagship Hybrid — 1,898,330 params)
  - best_cvmusenet_2d_4cls_13k.pt       (M5: AdaptedCVMuSeNet2D Baseline — 1,851,720 params)
  - best_real_rfnet_4cls_13k.pt         (M4: Real-GELU Twin — 1,901,294 params)
  - best_cv_rfnet_4cls_13k_cgelu.pt     (M3: CV-CGELU Log-SNR — 1,875,706 params)
  - best_cv_rfnet_4cls_13k_logsnr.pt    (M2: CV-ModReLU Log-SNR — 1,876,570 params)
  - best_cv_rfnet_4cls_13k_ft.pt        (M1: CV-ModReLU L1+FT — 1,876,570 params)

Study A (Narrowband AMC, RadioML 2018.01A) Checkpoints (Optional):
  - best_rffusion_cv_ac.pt              (CV_AC: Complex RFFusionAMC — 392,650 params)
  - best_rffusion_rv_ac.pt              (RV_AC: Real Twin — 401,508 params)
