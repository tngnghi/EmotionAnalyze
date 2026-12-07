def train_team_mlp(z):
    # PASTE / ADAPT PyTorch code inside this function.
    import torch, copy
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    torch.manual_seed(SEED)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net=nn.Sequential(nn.Linear(z["train"].shape[1],128),nn.ReLU(),nn.Dropout(0.2),
                      nn.Linear(128,64),nn.ReLU(),nn.Linear(64,28)).to(device)
    optimizer=torch.optim.Adam(net.parameters(),lr=0.001)
    loss_fn=nn.BCEWithLogitsLoss()
    loader=DataLoader(TensorDataset(torch.tensor(z["train"]),torch.tensor(Y["train"],dtype=torch.float32)),
                      batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(SEED))
    xv=torch.tensor(z["validation"],device=device)
    yv=torch.tensor(Y["validation"],dtype=torch.float32,device=device)
    best_loss=float("inf"); best=None; wait=0; history=[]
    for epoch in range(EPOCHS):
        net.train(); total=0
        for xb,yb in loader:
            xb,yb=xb.to(device),yb.to(device)
            optimizer.zero_grad(); loss=loss_fn(net(xb),yb); loss.backward(); optimizer.step()
            total+=loss.item()*len(xb)
        net.eval()
        with torch.no_grad(): val_loss=loss_fn(net(xv),yv).item()
        history.append({"epoch":epoch+1,"train_loss":total/len(z["train"]),"validation_loss":val_loss})
        print(history[-1])
        if val_loss<best_loss:
            best_loss=val_loss; best=copy.deepcopy(net.state_dict()); wait=0
        else:
            wait+=1
            if wait>=3: break
    net.load_state_dict(best); net.eval()
    torch.save({"state_dict":{k:v.cpu() for k,v in net.state_dict().items()},
                "input_dim":z["train"].shape[1],"label_names":LABEL_NAMES},OUT/"mlp_checkpoint.pt")
    def score(z_input):
        net.eval()
        with torch.no_grad():
            return np.concatenate([torch.sigmoid(net(torch.tensor(z_input[i:i+512],device=device))).cpu().numpy()
                                   for i in range(0,len(z_input),512)],axis=0)
    return score,history

if RUN_MLP:
    z=prepare_reduced(); start=time.perf_counter(); mlp_score,history=train_team_mlp(z)
    elapsed=time.perf_counter()-start
    def predict_mlp(texts, vec=vectorizer, reducer=svd, scale=scaler, score=mlp_score):
        return score(scale.transform(reducer.transform(vec.transform(list(texts)))).astype("float32"))
    register_model(f"mlp_{NGRAM_RANGE[1]}gram",val_scores=mlp_score(z["validation"]),
        val_ids=frames["validation"].id.tolist(),label_names=LABEL_NAMES,kind="probability",
        predict_texts=predict_mlp,train_seconds=elapsed,history=history,
        config={"hidden_layers":[128,64],"dropout":0.2,"learning_rate":0.001,"max_epochs":EPOCHS},
        test_scores=mlp_score(z["test"]) if FINAL_TEST else None,
        test_ids=frames["test"].id.tolist() if FINAL_TEST else None)
else:
    print("MLP not run. Enable RUN_MLP when ready; project requires the neural model.")

if RUN_REDUCED_LR:
    z=prepare_reduced(); start=time.perf_counter()
    control=OneVsRestClassifier(LogisticRegression(C=C_VALUE,max_iter=1000)).fit(z["train"],Y["train"])
    elapsed=time.perf_counter()-start
    def predict_control(texts,model=control,vec=vectorizer,reducer=svd,scale=scaler):
        return model.predict_proba(scale.transform(reducer.transform(vec.transform(list(texts)))))
    register_model(f"lr_reduced_{NGRAM_RANGE[1]}gram_C{C_VALUE}",val_scores=control.predict_proba(z["validation"]),
        val_ids=frames["validation"].id.tolist(),label_names=LABEL_NAMES,kind="probability",
        predict_texts=predict_control,train_seconds=elapsed,config={"C":C_VALUE},
        test_scores=control.predict_proba(z["test"]) if FINAL_TEST else None,
        test_ids=frames["test"].id.tolist() if FINAL_TEST else None)
