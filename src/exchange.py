def export_results():
    bundle=OUT/("results_"+RUN_ID+".zip")
    with zipfile.ZipFile(bundle,"w",compression=zipfile.ZIP_DEFLATED) as z:
        manifest={"mode":MODE,"data_signature":DATA_SIGNATURE,"labels":LABEL_NAMES,"runs":[]}
        for i,(name,r) in enumerate(RUNS.items()):
            key=f"model_{i}"
            entry={"key":key,"meta":r["meta"],"history":HISTORIES.get(name)}
            manifest["runs"].append(entry)
            for split,a in r["scores"].items():
                b=io.BytesIO(); np.savez_compressed(b,scores=a,ids=np.asarray(frames[split].id.tolist(),dtype=str))
                z.writestr(key+"_"+split+".npz",b.getvalue())
        z.writestr("manifest.json",json.dumps(manifest,indent=2))
    print("Result ZIP:",bundle)
    return bundle


def import_results(path):
    # Stage everything before changing RUNS; invalid bundles have no partial effects.
    pending={}; histories={}
    with zipfile.ZipFile(path) as z:
        manifest=json.loads(z.read("manifest.json"))
        assert manifest["mode"]==MODE and manifest["data_signature"]==DATA_SIGNATURE, "Different dataset/run mode"
        assert manifest["labels"]==LABEL_NAMES, "Different label order"
        for item in manifest["runs"]:
            meta=item["meta"]; name=meta["name"]
            if name in RUNS and meta["run_id"] == RUNS[name]["meta"]["run_id"]: continue
            assert re.fullmatch(r"[A-Za-z0-9_.-]+",name), "Invalid model name"
            assert name not in RUNS and name not in pending, "Duplicate model: "+name
            assert meta["data_signature"]==DATA_SIGNATURE and meta["labels"]==LABEL_NAMES
            assert np.isfinite(meta["threshold"])
            split_scores={}
            for split in ("validation","test"):
                member=item["key"]+"_"+split+".npz"
                if member not in z.namelist(): continue
                assert split!="test" or FINAL_TEST, "Enable FINAL_TEST only for locked final results."
                with np.load(io.BytesIO(z.read(member)),allow_pickle=False) as a:
                    split_scores[split]=check_scores(a["scores"],a["ids"].tolist(),split,meta["labels"],meta["kind"])
            assert "validation" in split_scores
            meta["metrics"]={s:metric_row(Y[s],a>=meta["threshold"]) for s,a in split_scores.items()}
            pending[name]={"meta":meta,"scores":split_scores}
            if item.get("history"): histories[name]=item["history"]
    RUNS.update(pending); HISTORIES.update(histories)
    print("Imported:",list(pending),"(comparison only; no live model loaded)")

