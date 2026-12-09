LABEL_NAMES = ["admiration","amusement","anger","annoyance","approval","caring","confusion",
 "curiosity","desire","disappointment","disapproval","disgust","embarrassment","excitement",
 "fear","gratitude","grief","joy","love","nervousness","optimism","pride","realization",
 "relief","remorse","sadness","surprise","neutral"]
team_data_directory = globals().get("TEAM_DATA_DIR")
if team_data_directory is not None:
    # An optional shared JSONL export replaces downloading data, before cleaning/hashing.
    if MODE != "GOEMOTIONS":
        raise ValueError("Use GOEMOTIONS mode for cleaned local GoEmotions files.")
    from src.neural_inputs import load_team_frames
    frames = load_team_frames(team_data_directory, LABEL_NAMES)
elif MODE == "GOEMOTIONS":
    from datasets import load_dataset
    ds = load_dataset("google-research-datasets/go_emotions", "simplified", revision=DATASET_REVISION)
    actual_names = ds["train"].features["labels"].feature.names
    assert list(actual_names) == LABEL_NAMES, "Label order differs: resolve before training."
    frames = {s: ds[s].to_pandas()[["id", "text", "labels"]].copy() for s in ("train","validation","test")}
else:
    # Synthetic, deliberately easy data to test all 28 outputs; NOT a real evaluation.
    frames = {}
    for s, repeats in [("train",12),("validation",3),("test",3)]:
        rows=[]
        for k in range(repeats):
            for j, name in enumerate(LABEL_NAMES):
                labels=[j]
                if k % 4 == 0 and j < 27: labels.append((j+1)%27)
                text="I express " + " and ".join(LABEL_NAMES[t] for t in labels) + f" about situation {k} in {s}"
                # Give synthetic rows independent context so SVD100 is not rank-deficient.
                # This changes DEMO fixtures only; real GoEmotions text is untouched.
                text += f" example_{s}_{k}_{j}"
                rows.append({"id":f"{s}_{k}_{j}","text":text,"labels":labels})
        frames[s]=pd.DataFrame(rows)

def encode_labels(frame):
    a=np.zeros((len(frame),len(LABEL_NAMES)),dtype=np.int64)
    for i, labels in enumerate(frame["labels"]):
        assert len(labels)>0 and all(0<=int(x)<28 for x in labels)
        a[i,list(labels)]=1
    return a

# Edit clean_frame below, not rows after encoding or fingerprint generation.
def clean_frame(frame):
    """Normalize text while preserving IDs and multilabel annotations."""
    frame = frame.copy()

    frame["text"] = frame["text"].map(
        lambda x: " ".join(x.split()).lower()
        if isinstance(x, str)
        else x
    )

    return frame
frames={s:clean_frame(f) for s,f in frames.items()}

for s,f in frames.items():
    print(f"Duplicate normalized texts in {s}: {f.text.duplicated().sum()}")
    assert f.id.is_unique and f.id.notna().all()
    assert f.text.map(lambda x:isinstance(x,str) and bool(x.strip())).all(), f"Empty text in {s}"
    f.reset_index(drop=True,inplace=True)
Y={s:encode_labels(f) for s,f in frames.items()}
for a,b in [("train","validation"),("train","test"),("validation","test")]:
    assert not set(frames[a].id)&set(frames[b].id), f"ID leakage: {a}/{b}"
    ta=set(frames[a].text.str.strip().str.lower()); tb=set(frames[b].text.str.strip().str.lower())
    print(f"Exact normalized-text overlap {a}/{b}: {len(ta & tb)} (audit before reporting)")
# Fingerprint actual text, labels and row order, not just split sizes.
h=hashlib.sha256()
for s,f in frames.items():
    for row in f.itertuples():
        h.update(json.dumps([s,str(row.id),row.text,[int(x) for x in row.labels]],ensure_ascii=False).encode())
DATA_SIGNATURE=h.hexdigest()
print("Split sizes:", {s:len(f) for s,f in frames.items()})
print("Data signature:",DATA_SIGNATURE)
