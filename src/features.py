from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
vectorizer=TfidfVectorizer(max_features=MAX_FEATURES,ngram_range=NGRAM_RANGE,
                          lowercase=True,strip_accents=None,stop_words=None,sublinear_tf=True)
X={"train":vectorizer.fit_transform(frames["train"].text)}
for s in ("validation","test"): X[s]=vectorizer.transform(frames[s].text)
# Test features may be transformed; test labels are not used for fitting/selection.
REDUCED={}; svd=None; scaler=None

def prepare_reduced():
    global REDUCED, svd, scaler
    if not REDUCED:
        n=min(SVD_COMPONENTS, X["train"].shape[1]-1, X["train"].shape[0]-1)
        assert n>=1
        svd=TruncatedSVD(n_components=n,random_state=SEED)
        z=svd.fit_transform(X["train"])
        scaler=StandardScaler().fit(z)
        REDUCED["train"]=scaler.transform(z).astype("float32")
        for s in ("validation","test"):
            REDUCED[s]=scaler.transform(svd.transform(X[s])).astype("float32")
    return REDUCED
FEATURE_CONFIG={"ngram_range":list(NGRAM_RANGE),"max_features":MAX_FEATURES,
                "sublinear_tf":True,"seed":SEED,"svd_components_requested":SVD_COMPONENTS}
print("TF-IDF shapes:",{s:x.shape for s,x in X.items()})
