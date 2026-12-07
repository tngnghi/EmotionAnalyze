from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.multiclass import OneVsRestClassifier

def train_team_lr():
    # PASTE / ADAPT Logistic Regression code here. Return a fitted estimator.
    return OneVsRestClassifier(LogisticRegression(C=C_VALUE,max_iter=1000,random_state=SEED),n_jobs=1).fit(X["train"],Y["train"])

def train_team_svm():
    # PASTE / ADAPT linear SVM code here. Return a fitted estimator.
    return OneVsRestClassifier(LinearSVC(C=C_VALUE,max_iter=5000,random_state=SEED),n_jobs=1).fit(X["train"],Y["train"])

for enabled,base,trainer,kind in [(RUN_LR,"lr",train_team_lr,"probability"),(RUN_SVM,"svm",train_team_svm,"margin")]:
    if not enabled: continue
    start=time.perf_counter(); model=trainer(); elapsed=time.perf_counter()-start
    score_method=model.predict_proba if kind=="probability" else model.decision_function
    def predict(texts, vectorizer=vectorizer, score_method=score_method):
        return score_method(vectorizer.transform(list(texts)))
    name=f"{base}_{NGRAM_RANGE[1]}gram_C{C_VALUE}"
    import joblib
    joblib.dump({"model":model,"vectorizer":vectorizer,"labels":LABEL_NAMES,"kind":kind},OUT/(name+".joblib"))
    register_model(name,val_scores=score_method(X["validation"]),val_ids=frames["validation"].id.tolist(),
        label_names=LABEL_NAMES,kind=kind,predict_texts=predict,train_seconds=elapsed,config={"C":C_VALUE},
        test_scores=score_method(X["test"]) if FINAL_TEST else None,
        test_ids=frames["test"].id.tolist() if FINAL_TEST else None)
