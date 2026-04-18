MIGRATION GUIDE — Running the Drywall Pipeline on Colab / Kaggle
================================================================


COLAB SETUP
-----------

1. Open a new Colab notebook.
   Runtime → Change runtime type → GPU (T4 recommended, ~16 GB VRAM).

2. Mount Google Drive:
      from google.colab import drive
      drive.mount('/content/drive')

3. Get the project files (pick one):
   Option A — GitHub clone:
      !git clone https://github.com/YOUR_USERNAME/drywall-prompted-seg.git /content/drywall
      %cd /content/drywall

   Option B — from Drive (if you uploaded a zip):
      !cp -r /content/drive/MyDrive/drywall-prompted-seg /content/drywall
      %cd /content/drywall

4. Install dependencies:
      !pip install transformers albumentations opencv-python-headless \
                  pycocotools roboflow tqdm pyyaml scikit-learn

5. Open notebooks/02_train_colab.ipynb and run cells top to bottom.
   OR run scripts directly — see "RUNNING SCRIPTS" below.


KAGGLE SETUP
------------

1. Create a new Notebook. Settings → Accelerator → GPU P100 or T4 (~16 GB VRAM).

2. Add the dataset:
   - Upload your project folder as a Kaggle Dataset (zipped).
   - In the notebook: Add data → Your datasets → select the uploaded dataset.
   - The dataset will be mounted at /kaggle/input/YOUR-DATASET-NAME/.

3. Copy files to a writable location (Kaggle input is read-only):
      import shutil, os
      shutil.copytree('/kaggle/input/YOUR-DATASET-NAME/drywall', '/kaggle/working/drywall')
      os.chdir('/kaggle/working/drywall')

4. Install dependencies:
      !pip install transformers albumentations opencv-python-headless \
                  pycocotools tqdm pyyaml scikit-learn
      # Note: roboflow not needed if you upload data manually

5. Data:
   - If your processed data is already in the Kaggle dataset, it will be at
     /kaggle/input/YOUR-DATASET-NAME/drywall/data/processed/
   - Copy it to the working directory along with the project files (step 3).


DATA PREPARATION (if not already done)
---------------------------------------

  - Download from Roboflow:
      !python data/download_data.py --api_key YOUR_ROBOFLOW_API_KEY

  - Convert COCO annotations to binary masks and create splits:
      !python data/prepare_data.py --visualize

  After this, data/processed/ should contain:
      data/processed/crack/train/images/
      data/processed/crack/train/masks/
      data/processed/crack/val/
      data/processed/crack/test/
      data/processed/taping/train/
      ...


RUNNING SCRIPTS
---------------

Train (3 seeds — run each one after the previous finishes):
      python src/train.py --config configs/config.yaml --seed 42   --batch_size 16 --run_name seed_42
      python src/train.py --config configs/config.yaml --seed 1337 --batch_size 16 --run_name seed_1337
      python src/train.py --config configs/config.yaml --seed 2025 --batch_size 16 --run_name seed_2025

  - Use --batch_size 2 on local GPU with 4 GB VRAM (RTX 3050 Ti etc.).
  - Use --batch_size 16 on Colab/Kaggle T4.

Threshold tuning (run on best seed only — highest val Dice):
      python src/threshold_tune.py \
          --checkpoint runs/checkpoints/seed_42 \
          --config configs/config.yaml

  - Note the printed thresholds for crack and taping. Use them in all subsequent steps.

Evaluation on test set:
      python src/eval.py \
          --checkpoint runs/checkpoints/seed_42 \
          --config configs/config.yaml \
          --split test \
          --threshold_crack 0.35 \
          --threshold_taping 0.50

Generate prediction masks:
      python src/predict.py \
          --checkpoint runs/checkpoints/seed_42 \
          --config configs/config.yaml \
          --split test \
          --threshold_crack 0.35 \
          --threshold_taping 0.50

Generate report visualizations:
      python src/viz.py \
          --checkpoint runs/checkpoints/seed_42 \
          --config configs/config.yaml

Zero-shot baseline (no fine-tuning needed):
      python baselines/clipseg_zeroshot.py \
          --config configs/config.yaml \
          --split test

Grounded-SAM-2 baseline (Colab only — needs extra install):
      pip install groundingdino-py
      pip install git+https://github.com/facebookresearch/segment-anything-2.git
      mkdir -p weights
      wget -O weights/groundingdino_swint_ogc.pth \
          https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth
      wget -O weights/sam2_hiera_small.pt \
          https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt
      python baselines/grounded_sam2.py --data_root data/processed --split test


SAVING RESULTS (Colab)
-----------------------

After all scripts finish, save to Drive before the session expires:
      import shutil
      save_dir = "/content/drive/MyDrive/drywall-results"
      shutil.copytree("runs",          f"{save_dir}/runs",          dirs_exist_ok=True)
      shutil.copytree("predictions",   f"{save_dir}/predictions",   dirs_exist_ok=True)
      shutil.copytree("report/figures",f"{save_dir}/figures",       dirs_exist_ok=True)


SAVING RESULTS (Kaggle)
------------------------

Kaggle auto-saves /kaggle/working/ at the end of a committed run.
You can also download manually:
  - In the notebook sidebar: Output → Download all outputs.
  - Key files: runs/eval_results.json, runs/checkpoints/, predictions/, report/figures/


IMPORTANT NOTES
---------------

- Never run eval.py or predict.py against the test split before threshold_tune.py is done.
  Threshold must be fixed on validation first.

- On Colab the session will disconnect after ~12 hours of inactivity.
  Save checkpoints to Drive after each seed finishes — do not wait until all 3 are done.

- If Colab disconnects mid-training, training can be resumed from the last saved checkpoint
  if your train.py supports --resume (check the script). Otherwise rerun from seed start.

- The config file (configs/config.yaml) controls all hyperparameters.
  Do not hardcode values in scripts — edit the config instead.

- batch_size in the config is for local use. Pass --batch_size 16 on command line for Colab/Kaggle.


OUTPUT FILE SUMMARY
-------------------

  runs/checkpoints/seed_42/model.pt    — trained weights
  runs/eval_results.json               — IoU, Dice, consistency metrics
  runs/zeroshot_results.json           — zero-shot baseline numbers
  runs/grounded_sam2_results.json      — Grounded-SAM-2 baseline numbers
  predictions/crack/test/*.png         — binary prediction masks for crack
  predictions/taping/test/*.png        — binary prediction masks for taping
  report/figures/                      — triptychs and plots for the report
