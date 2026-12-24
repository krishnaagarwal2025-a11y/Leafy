# Running Leafy V2 on Free Kaggle GPU (Alternative When Colab Daily Quota Resets)

Kaggle Notebooks provide **30 hours/week of free T4×2 or P100 GPU quota** with up to 12-hour continuous sessions (no daily lockout after ~1.5 hrs like free Colab).

1. Go to https://www.kaggle.com/code → **New Notebook**.
2. Open **Settings** (right sidebar):
   - **Accelerator:** `GPU T4 x2` (or `GPU P100`)
   - **Internet:** `On` (required to clone `leafy-v2` and fetch pinned AppleLeaf9/PlantVillage/Cornell images)
3. Paste & run in Cell 1:
   ```python
   !git clone --branch leafy-v2 --single-branch https://github.com/krishnaagarwal2025-a11y/Leafy.git /kaggle/working/Leafy-V2
   %cd /kaggle/working/Leafy-V2
   !pip install -q faiss-cpu transformers==4.57.6 pyarrow
   import torch; assert torch.cuda.is_available(), "Enable GPU accelerator in Kaggle Settings!"
   print(torch.cuda.get_device_name(0), torch.__version__)
   ```
4. Upload or run the cells from `experiments/v2/expanded/Leafy_V2_GPU.ipynb` (Cells 3–10, replacing `/content/` with `/kaggle/working/`).
   - Stage A (unmasked `resnet18`, `efficientnet_b0`, `efficientnet_b3`, `convnext_tiny`) finishes in **~18–22 min**.
   - Stage B immediately runs **CLIP/FAISS retrieval**, **pair evaluation**, and **untouched Cornell Plant Pathology 2020 external validation (1,559 images)**.
   - Stage C runs cached adaptive-masked ablations + **9-class taxonomy expansion** (`brown_spot`, `grey_spot`, `mosaic`).
5. Download `/kaggle/working/leafy-v2-core-results.zip` (and `leafy-v2-full-results.zip`) from the **Output** tab and extract locally under `artifacts/v2/expanded_runs/` — the Streamlit app on `leafy-v2` automatically discovers completed V2 checkpoints!
