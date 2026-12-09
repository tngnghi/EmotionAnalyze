if not globals().get("EVALUATION_ONLY", False):
    save_live_packages()
else:
    print("Evaluation-only run: skipping live model export.")

import importlib.metadata as im, shutil
versions={p:im.version(p) for p in ["numpy","pandas","scikit-learn","scipy","plotly","ipywidgets"]}
for optional in ["torch","datasets"]:
    try: versions[optional]=im.version(optional)
    except im.PackageNotFoundError: pass
(OUT/"environment.json").write_text(json.dumps(versions,indent=2))
(OUT/"run_config.json").write_text(json.dumps({"mode":MODE,"data_signature":DATA_SIGNATURE,
    "label_names":LABEL_NAMES,"dataset_revision":DATASET_REVISION,"features":FEATURE_CONFIG,
    "final_test":FINAL_TEST,"author":AUTHOR},indent=2))
# Saving feature objects supports trusted local restoration of the MLP checkpoint.
import joblib
joblib.dump({"vectorizer":vectorizer,"svd":svd,"scaler":scaler,"label_names":LABEL_NAMES},OUT/"preprocessing.joblib")
export_results() # include any newly imported results
archive=shutil.make_archive(str(OUT)+"_presentation_assets","zip",OUT)
print("All current artifacts:",archive)
# Download (uncomment in Colab):
# from google.colab import files
# files.download(archive)
