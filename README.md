# EmotionAnalyze — team workspaces

This is a reorganization of the supplied EmotionAnalyzer notebook. No actual GoEmotions training results are included. The default synthetic DEMO mode checks integration only.

## Nghi: set up once
1. Extract the ZIP. Copy the CONTENTS of EmotionAnalyze_Team into your existing GitHub repository on a `team-workspaces` branch. Preserve any existing teammate work; resolve collisions rather than replacing files blindly.
2. Commit, open a pull request, and merge after checking the demo. This package does not change your remote repository by itself.
3. Give members collaborator access as appropriate. Share the repository and the notebook links below.
4. Agree on configs/base.json (GOEMOTIONS, seed, features, dataset revision). Pin a known dataset commit before comparing experiments. Record the shared data fingerprint.
5. Create one GitHub issue per work package. Each member claims an issue and edits only their files on a task branch. Nghi maintains final integration and dashboard.

## Workspaces
- notebooks/01_Data_Analysis.ipynb: src/data.py and src/analysis.py
- notebooks/02_Linear_Models.ipynb: src/linear_models.py
- notebooks/03_Neural_Model.ipynb: src/neural_model.py
- notebooks/04_Evaluation.ipynb: src/evaluation.py and src/exchange.py
- notebooks/05_Dashboard.ipynb: Nghi; src/dashboard.py and slides
- notebooks/00_Final_Integration.ipynb: Nghi integrates reviewed work

Shared src/features.py, registration.py and base configuration require coordination. Do not change label order or splits independently. All scripts run through `%run -i` in a prepared notebook namespace; they are not independent CLI programs.

## Colab links (work AFTER these files are merged to main)
- [Data audit and analysis](https://colab.research.google.com/github/tngnghi/EmotionAnalyze/blob/main/notebooks/01_Data_Analysis.ipynb)
- [Logistic Regression and SVM](https://colab.research.google.com/github/tngnghi/EmotionAnalyze/blob/main/notebooks/02_Linear_Models.ipynb)
- [Two-hidden-layer neural model](https://colab.research.google.com/github/tngnghi/EmotionAnalyze/blob/main/notebooks/03_Neural_Model.ipynb)
- [Import team outputs and evaluate](https://colab.research.google.com/github/tngnghi/EmotionAnalyze/blob/main/notebooks/04_Evaluation.ipynb)
- [Nghi: dashboard and presentation](https://colab.research.google.com/github/tngnghi/EmotionAnalyze/blob/main/notebooks/05_Dashboard.ipynb)
- [Final reproducible integration](https://colab.research.google.com/github/tngnghi/EmotionAnalyze/blob/main/notebooks/00_Final_Integration.ipynb)

## Parallel workflow
Start from latest main → create feature branch → edit owned files → run personal notebook → export artifacts → push → open PR → teammate reviews → merge. Do not all edit final integration. Saving a notebook in Drive does not push code to GitHub. Runtime files/models are not shared between users.

Use the Colab source ZIP mode immediately; GitHub mode becomes usable after the structure is in the repo. Colab does not automatically pull updates into an existing checkout. Save work before pulling.

## Model handoff
Result ZIP: JSON metadata plus NPZ scores/IDs, label order, threshold, dataset signature; evaluation checks alignment. Live model: matching *_live.joblib with estimator or MLP state, vectorizer, SVD/scaler where needed, labels and threshold. Only load trusted teammate joblib files. Reduced-LR/custom live export is not automatic; those contributors must add a loader or use the standard LR/SVM/MLP for the demo.

Use a shared Drive folder for large artifacts and distinct per-author run directories. Commit small CSV/JSON summaries to results/<run-id>/; keep raw data and checkpoints outside Git. Archive files before Colab disconnects. Clear cell outputs before routine notebook commits; retain evidence as exported figures/tables.

## Tracking
GitHub issue status: Not started → In progress → Ready for review → Done. Required update: task, files edited, working command/notebook, blockers, latest commit, artifact link. A task is Done when another member can reproduce or load it.

## Configuration and evaluation
A new-run cell explicitly resets memory. Model experiment IDs include the author/timestamp run ID. Cleaning runs before encoding and hashing. Validation tunes thresholds; FINAL_TEST stays False until configurations are locked. Same dataset signatures do not guarantee identical feature settings: compare saved feature/model configuration too.

CPU is sufficient for sklearn; a GPU only accelerates the PyTorch part. MLP is 100→128→64→28; logits + BCEWithLogitsLoss during training and sigmoid at inference. Whole training grids and research interpretation remain team work.

## Sources
https://aclanthology.org/2020.acl-main.372/
https://huggingface.co/datasets/google-research-datasets/go_emotions

Adapted from the team's uploaded notebook with AI assistance. Review and explain code according to course requirements.
