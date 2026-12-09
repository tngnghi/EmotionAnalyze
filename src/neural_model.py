# Keep neural-network settings together so each experiment is easy to explain.
# These names are prefixed because %run -i shares variables with the notebook.
MLP_LABEL_COUNT = 28
MLP_INPUT_FEATURE_COUNT = 100
MLP_FIRST_HIDDEN_SIZE = 128
MLP_SECOND_HIDDEN_SIZE = 64
MLP_DROPOUT_RATE = 0.2
MLP_LEARNING_RATE = 0.001

# Use the proposal's training limits and small batches for this dense network.
MLP_TRAIN_BATCH_SIZE = 64
MLP_EVALUATION_BATCH_SIZE = 512
MLP_FIRST_EPOCH = 1
MLP_MAX_EPOCHS = 20
MLP_EARLY_STOPPING_PATIENCE = 3
MLP_DATA_LOADER_WORKERS = 0
MLP_CPU_THREAD_LIMIT = 4

# Keep scoring and checkpoint verification settings separate from training.
MLP_DEFAULT_THRESHOLD = 0.5
MLP_RELOAD_EXAMPLE_COUNT = 8
MLP_RELOAD_ABSOLUTE_TOLERANCE = 1e-5
MLP_RELOAD_RELATIVE_TOLERANCE = 1e-5
MLP_SECONDS_PER_MINUTE = 60
MLP_FEATURE_DTYPE = np.float32
MLP_BINARY_TARGET_VALUES = (0, 1)

# Reuse the team's split names and artifact names without changing their contracts.
MLP_TRAIN_SPLIT = "train"
MLP_VALIDATION_SPLIT = "validation"
MLP_TEST_SPLIT = "test"
MLP_TRAINING_SPLITS = (MLP_TRAIN_SPLIT, MLP_VALIDATION_SPLIT)
MLP_ALL_SPLITS = (*MLP_TRAINING_SPLITS, MLP_TEST_SPLIT)
MLP_REAL_DATA_MODE = "GOEMOTIONS"
MLP_CPU_DEVICE = "cpu"
MLP_CUDA_DEVICE = "cuda"
MLP_SCORE_KIND = "probability"
MLP_MODEL_PREFIX = "mlp_"
MLP_RUN_SEPARATOR = "__"
MLP_CHECKPOINT_FILENAME = "mlp_checkpoint.pt"
MLP_TRAINING_METRICS_FILENAME = "mlp_training_metrics.csv"
MLP_HISTORY_FILENAME = "mlp_training_history.csv"
MLP_REDUCED_FILENAME_TEMPLATE = "mlp_reduced_{split}.npz"


def mlp_training_inputs(z):
    """Check the shared features and targets without refitting or reordering them."""
    # Confirm that the shared target columns still describe 28 distinct labels.
    reduced_features = z
    label_count = len(LABEL_NAMES)
    unique_label_count = len(set(LABEL_NAMES))
    has_expected_labels = label_count == MLP_LABEL_COUNT and unique_label_count == MLP_LABEL_COUNT
    if not has_expected_labels:
        raise ValueError(f"The neural network requires the shared {MLP_LABEL_COUNT}-label order.")

    # Convert each split to the same numeric type before checking its contents.
    inputs = {}
    targets = {}
    for split in MLP_TRAINING_SPLITS:
        split_inputs = np.asarray(reduced_features[split], dtype=MLP_FEATURE_DTYPE)
        split_targets = np.asarray(Y[split], dtype=MLP_FEATURE_DTYPE)

        # A feature matrix must have one row per comment and one column per input.
        has_matrix_shape = split_inputs.ndim == 2
        if not has_matrix_shape:
            raise ValueError(f"{split}: expected nonempty reduced features shaped N x D.")
        example_count, feature_count = split_inputs.shape
        has_features = example_count > 0 and feature_count > 0
        if not has_features:
            raise ValueError(f"{split}: expected nonempty reduced features shaped N x D.")

        # Match every comment to a binary target for every emotion.
        expected_target_shape = (example_count, MLP_LABEL_COUNT)
        has_matching_targets = split_targets.shape == expected_target_shape
        if not has_matching_targets:
            raise ValueError(f"{split}: targets must have shape {expected_target_shape}.")

        # Reject invalid numbers before they reach the loss calculation.
        features_are_finite = np.isfinite(split_inputs).all()
        targets_are_binary = np.isin(split_targets, MLP_BINARY_TARGET_VALUES).all()
        if not features_are_finite or not targets_are_binary:
            raise ValueError(f"{split}: features must be finite and targets must be binary.")

        # Keep the dataset's requirement that each comment has an assigned label.
        positive_label_counts = split_targets.sum(axis=1)
        has_unlabeled_comments = (positive_label_counts == 0).any()
        if has_unlabeled_comments:
            raise ValueError(f"{split}: every training example needs at least one label.")
        inputs[split] = split_inputs
        targets[split] = split_targets

    # Both splits must pass through the same shared SVD representation.
    training_width = inputs[MLP_TRAIN_SPLIT].shape[1]
    validation_width = inputs[MLP_VALIDATION_SPLIT].shape[1]
    widths_match = training_width == validation_width
    if not widths_match:
        raise ValueError("Training and validation must use the same reduced features.")

    # Small synthetic demos may have fewer features; real runs must follow the proposal.
    is_real_data = MODE == MLP_REAL_DATA_MODE
    has_proposal_width = training_width == MLP_INPUT_FEATURE_COUNT
    if is_real_data and not has_proposal_width:
        raise ValueError(f"The proposal requires {MLP_INPUT_FEATURE_COUNT} SVD features for the real-data run.")
    return inputs, targets


def train_team_mlp(z):
    """Train the MLP and return its scoring function and epoch-by-epoch history.

    Run with %run -i after shared setup/data/features. Lecture: Wee4_2.pdf,
    pages 12 (MLP), 15/24 (sigmoid/BCE), and 27 (the training loop).
    """
    # Load PyTorch only when training is requested by the notebook.
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    # Start with validated inputs and an epoch count within the proposal's limit.
    inputs, targets = mlp_training_inputs(z)
    epochs = int(EPOCHS)
    epochs_are_boolean = isinstance(EPOCHS, bool)
    epochs_are_whole = epochs == EPOCHS
    epochs_are_in_range = MLP_FIRST_EPOCH <= epochs <= MLP_MAX_EPOCHS
    if epochs_are_boolean or not epochs_are_whole or not epochs_are_in_range:
        raise ValueError(f"Set EPOCHS to an integer from {MLP_FIRST_EPOCH} to {MLP_MAX_EPOCHS}, as specified in the proposal.")
    input_count = inputs[MLP_TRAIN_SPLIT].shape[1]

    # Reuse the shared seed so rerunning the same experiment starts consistently.
    torch.manual_seed(SEED)
    cuda_is_available = torch.cuda.is_available()
    if cuda_is_available:
        torch.cuda.manual_seed_all(SEED)

    # Select a device and avoid excessive CPU threads for these small matrices.
    device_name = MLP_CUDA_DEVICE if cuda_is_available else MLP_CPU_DEVICE
    device = torch.device(device_name)
    available_threads = torch.get_num_threads()
    cpu_thread_count = min(MLP_CPU_THREAD_LIMIT, available_threads)
    torch.set_num_threads(cpu_thread_count)

    def build_network():
        # Learn the first combination of input features and regularize it with dropout.
        first_layer = nn.Linear(input_count, MLP_FIRST_HIDDEN_SIZE)
        first_activation = nn.ReLU()
        dropout = nn.Dropout(MLP_DROPOUT_RATE)

        # Combine those learned features again, then produce one logit per emotion.
        second_layer = nn.Linear(MLP_FIRST_HIDDEN_SIZE, MLP_SECOND_HIDDEN_SIZE)
        second_activation = nn.ReLU()
        output_layer = nn.Linear(MLP_SECOND_HIDDEN_SIZE, MLP_LABEL_COUNT)

        # Preserve this layer order because the team's live loader reconstructs it.
        layers = (first_layer, first_activation, dropout,
                  second_layer, second_activation, output_layer)
        network = nn.Sequential(*layers)
        return network

    # Build the model and pair its logits with numerically stable binary cross-entropy.
    net = build_network()
    net = net.to(device)
    parameters = net.parameters()
    optimizer = torch.optim.Adam(parameters, lr=MLP_LEARNING_RATE)
    loss_fn = nn.BCEWithLogitsLoss()

    # Store input and target tensors together so minibatches keep their row alignment.
    datasets = {}
    for split in MLP_TRAINING_SPLITS:
        input_tensor = torch.from_numpy(inputs[split])
        target_tensor = torch.from_numpy(targets[split])
        datasets[split] = TensorDataset(input_tensor, target_tensor)

    # Shuffle only training batches, using a dedicated seeded random generator.
    training_dataset = datasets[MLP_TRAIN_SPLIT]
    shuffle_generator = torch.Generator().manual_seed(SEED)
    loader = DataLoader(training_dataset, batch_size=MLP_TRAIN_BATCH_SIZE,
                        shuffle=True, generator=shuffle_generator,
                        num_workers=MLP_DATA_LOADER_WORKERS)

    # Keep evaluation batches in order and disable shuffling for both splits.
    evaluation_loaders = {}
    for split, dataset in datasets.items():
        split_loader = DataLoader(dataset, batch_size=MLP_EVALUATION_BATCH_SIZE,
                                  shuffle=False, num_workers=MLP_DATA_LOADER_WORKERS)
        evaluation_loaders[split] = split_loader

    @torch.no_grad()
    def mean_loss(split):
        # Evaluate without dropout or gradients so the two loss curves are comparable.
        net.eval()
        total_weighted_loss = 0.0
        evaluation_loader = evaluation_loaders[split]
        for batch_inputs, batch_targets in evaluation_loader:
            batch_inputs = batch_inputs.to(device)
            batch_targets = batch_targets.to(device)
            logits = net(batch_inputs)
            batch_loss = loss_fn(logits, batch_targets)

            # Weight the final short batch by its actual number of examples.
            batch_count = len(batch_inputs)
            loss_value = batch_loss.item()
            weighted_loss = loss_value * batch_count
            total_weighted_loss += weighted_loss

        example_count = len(inputs[split])
        average_loss = total_weighted_loss / example_count
        return average_loss

    # Track the best checkpoint and the consecutive epochs without improvement.
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    stale_epochs = 0
    history = []

    # Show the model size before beginning the training loop from lecture page 27.
    parameter_sizes = (parameter.numel() for parameter in net.parameters())
    parameter_count = sum(parameter_sizes)
    print(f"MLP: {input_count} -> {MLP_FIRST_HIDDEN_SIZE} -> {MLP_SECOND_HIDDEN_SIZE} "
          f"-> {MLP_LABEL_COUNT}; {parameter_count:,} parameters on {device}")

    for epoch in range(MLP_FIRST_EPOCH, epochs + 1):
        # Begin a new epoch with dropout enabled for learning.
        epoch_start = time.perf_counter()
        optimization_loss_total = 0.0
        net.train()

        for batch_inputs, batch_targets in loader:
            # Move this minibatch to the selected device and clear old gradients.
            batch_inputs = batch_inputs.to(device)
            batch_targets = batch_targets.to(device)
            optimizer.zero_grad(set_to_none=True)

            # Predict emotion logits and calculate how far they are from the labels.
            logits = net(batch_inputs)
            loss = loss_fn(logits, batch_targets)
            loss_is_finite = torch.isfinite(loss).item()
            if not loss_is_finite:
                raise ValueError("Nonfinite training loss; inspect the features and targets.")

            # Backpropagate the error, then let Adam update the model weights.
            loss.backward()
            optimizer.step()

            # Accumulate an example-weighted optimization loss for this epoch.
            batch_count = len(batch_inputs)
            loss_value = loss.item()
            weighted_loss = loss_value * batch_count
            optimization_loss_total += weighted_loss

        # Measure both splits with dropout disabled after the epoch's weight updates.
        training_loss = mean_loss(MLP_TRAIN_SPLIT)
        validation_loss = mean_loss(MLP_VALIDATION_SPLIT)
        losses_are_finite = np.isfinite([training_loss, validation_loss]).all()
        if not losses_are_finite:
            raise ValueError("Nonfinite training or validation loss.")

        # Record the fields consumed by the team's charts and result exports.
        epoch_seconds = time.perf_counter() - epoch_start
        training_example_count = len(inputs[MLP_TRAIN_SPLIT])
        optimization_loss = optimization_loss_total / training_example_count
        epoch_record = {"epoch": epoch, "train_loss": training_loss,
                        "validation_loss": validation_loss,
                        "optimization_loss": optimization_loss,
                        "epoch_seconds": epoch_seconds}
        history.append(epoch_record)

        # Print measured progress and estimate the full training time after one epoch.
        print(f"Epoch {epoch:02d}/{epochs}: train={training_loss:.4f}, "
              f"validation={validation_loss:.4f}, {epoch_seconds:.1f}s")
        if epoch == MLP_FIRST_EPOCH:
            estimated_minutes = epoch_seconds * epochs / MLP_SECONDS_PER_MINUTE
            print(f"At this epoch's rate, {epochs} epochs take about "
                  f"{estimated_minutes:.1f} minutes; early stopping may finish sooner.")

        # Copy improved weights to CPU so later updates cannot change the best state.
        validation_improved = validation_loss < best_loss
        if validation_improved:
            best_loss = validation_loss
            best_epoch = epoch
            stale_epochs = 0
            best_state = {}
            for name, weight in net.state_dict().items():
                detached_weight = weight.detach()
                cpu_weight = detached_weight.cpu()
                best_state[name] = cpu_weight.clone()
        else:
            # Stop after the configured number of consecutive unsuccessful epochs.
            stale_epochs += 1
            patience_exhausted = stale_epochs >= MLP_EARLY_STOPPING_PATIENCE
            if patience_exhausted:
                print(f"Early stopping after {MLP_EARLY_STOPPING_PATIENCE} "
                      "epochs without better validation loss.")
                break

    # Restore the best validation-loss model before generating any reported scores.
    net.load_state_dict(best_state)
    net.eval()
    checkpoint_path = OUT / MLP_CHECKPOINT_FILENAME
    checkpoint_labels = list(LABEL_NAMES)
    checkpoint_seed = int(SEED)
    checkpoint_run_id = globals().get("RUN_ID")
    checkpoint_data_signature = globals().get("DATA_SIGNATURE")

    # Save the exact checkpoint structure expected by the shared dashboard loader.
    checkpoint = {"state_dict": best_state, "input_dim": input_count,
                  "label_names": checkpoint_labels, "best_epoch": best_epoch,
                  "best_validation_loss": best_loss, "seed": checkpoint_seed,
                  "run_id": checkpoint_run_id, "data_signature": checkpoint_data_signature}
    torch.save(checkpoint, checkpoint_path)

    @torch.no_grad()
    def score(z_input):
        # Accept reduced numerical features while preserving their original row order.
        values = np.asarray(z_input, dtype=MLP_FEATURE_DTYPE)
        is_matrix = values.ndim == 2
        has_expected_width = is_matrix and values.shape[1] == input_count
        values_are_finite = np.isfinite(values).all()
        if not has_expected_width or not values_are_finite:
            raise ValueError(f"Expected finite reduced features shaped N x {input_count}.")

        # An empty text list should produce a correctly shaped empty score matrix.
        example_count = len(values)
        output_shape = (example_count, MLP_LABEL_COUNT)
        if example_count == 0:
            return np.empty(output_shape, dtype=MLP_FEATURE_DTYPE)

        # Score each batch in evaluation mode, applying sigmoid exactly once.
        net.eval()
        probability_batches = []
        for start in range(0, example_count, MLP_EVALUATION_BATCH_SIZE):
            end = start + MLP_EVALUATION_BATCH_SIZE
            batch_values = values[start:end]
            batch_tensor = torch.from_numpy(batch_values)
            batch_tensor = batch_tensor.to(device)

            # Move probabilities back to CPU for the shared NumPy-based evaluator.
            logits = net(batch_tensor)
            probabilities = torch.sigmoid(logits)
            batch_scores = probabilities.cpu().numpy()
            probability_batches.append(batch_scores)

        combined_scores = np.concatenate(probability_batches, axis=0)
        return combined_scores

    # Recreate the same network on CPU using only the saved checkpoint.
    saved_checkpoint = torch.load(checkpoint_path, map_location=MLP_CPU_DEVICE, weights_only=True)
    restored = build_network()
    restored = restored.to(MLP_CPU_DEVICE)
    restored.load_state_dict(saved_checkpoint["state_dict"])
    restored.eval()

    # Check a few validation examples through the reloaded model and the original.
    example_features = inputs[MLP_VALIDATION_SPLIT][:MLP_RELOAD_EXAMPLE_COUNT]
    example_tensor = torch.from_numpy(example_features)
    with torch.no_grad():
        restored_logits = restored(example_tensor)
        restored_probabilities = torch.sigmoid(restored_logits)
        reloaded_scores = restored_probabilities.numpy()
    original_scores = score(example_features)

    # Allow small float32 differences when the original model used a GPU.
    np.testing.assert_allclose(original_scores, reloaded_scores,
                               atol=MLP_RELOAD_ABSOLUTE_TOLERANCE,
                               rtol=MLP_RELOAD_RELATIVE_TOLERANCE)

    # Attach JSON-compatible training details without changing the return contract.
    hidden_sizes = [MLP_FIRST_HIDDEN_SIZE, MLP_SECOND_HIDDEN_SIZE]
    score.training_info = {
        "hidden_layers": hidden_sizes, "dropout": MLP_DROPOUT_RATE,
        "learning_rate": MLP_LEARNING_RATE, "max_epochs": epochs,
        "batch_size": MLP_TRAIN_BATCH_SIZE, "patience": MLP_EARLY_STOPPING_PATIENCE,
        "input_dim": input_count, "seed": checkpoint_seed, "device": str(device),
        "best_epoch": best_epoch, "best_validation_loss": best_loss,
        "curve_loss": "evaluation mode; dropout disabled for both splits",
        "timing_scope": "MLP fit, epoch evaluations, checkpoint and reload check; excludes TF-IDF/SVD",
    }
    print(f"Restored best epoch {best_epoch}; checkpoint reload check passed.")
    return score, history


def make_mlp_predictor(text_vectorizer, feature_reducer, feature_scaler, reduced_score):
    """Capture the fitted preprocessing used by this particular model."""
    def predict_texts(texts):
        # Treat a single comment as one example, rather than a sequence of characters.
        if isinstance(texts, str):
            comments = [texts]
        else:
            comments = list(texts)

        # Reject blank comments but support an empty batch for callers that need it.
        comments_are_valid = all(isinstance(comment, str) and comment.strip() for comment in comments)
        if not comments_are_valid:
            raise ValueError("Provide nonempty comment strings.")
        if not comments:
            empty_shape = (0, MLP_LABEL_COUNT)
            return np.empty(empty_shape, dtype=MLP_FEATURE_DTYPE)

        # Match shared whitespace cleaning, then replay the fitted feature pipeline.
        cleaned_comments = [" ".join(comment.split()) for comment in comments]
        word_features = text_vectorizer.transform(cleaned_comments)
        reduced_features = feature_reducer.transform(word_features)
        scaled_features = feature_scaler.transform(reduced_features)

        # Send only the final float32 inputs into the trained neural network.
        model_inputs = scaled_features.astype(MLP_FEATURE_DTYPE)
        probabilities = reduced_score(model_inputs)
        return probabilities

    return predict_texts


if RUN_MLP:
    # Require a fresh run before another MLP can overwrite the shared checkpoint.
    registered_bases = [name.split(MLP_RUN_SEPARATOR, 1)[0] for name in RUNS]
    already_has_mlp = any(name.startswith(MLP_MODEL_PREFIX) for name in registered_bases)
    if already_has_mlp:
        raise ValueError("An MLP is already registered. Export it, then start an explicit NEW run before retraining.")

    # Reuse the shared SVD/scaler, then measure neural training separately from preprocessing.
    reduced_features = prepare_reduced()
    training_start = time.perf_counter()
    mlp_score, history = train_team_mlp(reduced_features)
    training_seconds = time.perf_counter() - training_start

    # Capture the current fitted objects for the dashboard's raw-text prediction callback.
    predict_mlp = make_mlp_predictor(vectorizer, svd, scaler, mlp_score)
    minimum_ngram, maximum_ngram = NGRAM_RANGE
    base_name = f"{MLP_MODEL_PREFIX}{maximum_ngram}gram"
    training_config = mlp_score.training_info
    # Identify the shared fitted inputs when this run consumes Shawyan's handoff.
    preprocessing_provenance = globals().get("NEURAL_PREPROCESSING_PROVENANCE")
    if preprocessing_provenance is not None:
        training_config["preprocessing_source"] = preprocessing_provenance["source"]
        training_config["preprocessing_refitted"] = False

    # Prepare validation outputs before asking the shared evaluator to select a threshold.
    validation_features = reduced_features[MLP_VALIDATION_SPLIT]
    validation_frame = frames[MLP_VALIDATION_SPLIT]
    validation_prediction_start = time.perf_counter()
    validation_scores = mlp_score(validation_features)
    validation_prediction_seconds = time.perf_counter() - validation_prediction_start
    validation_ids = validation_frame.id.tolist()
    training_config["validation_prediction_seconds"] = validation_prediction_seconds
    training_config["prediction_example_count"] = len(validation_features)
    training_config["prediction_timing_scope"] = "Neural scores on reduced features; excludes text preprocessing."

    # Leave test predictions untouched until the group's final-test flag is enabled.
    test_scores = None
    test_ids = None
    if FINAL_TEST:
        test_features = reduced_features[MLP_TEST_SPLIT]
        test_frame = frames[MLP_TEST_SPLIT]
        test_scores = mlp_score(test_features)
        test_ids = test_frame.id.tolist()

    # Use the existing shared registration contract, label order, and threshold search.
    register_model(base_name, val_scores=validation_scores, val_ids=validation_ids,
                   label_names=LABEL_NAMES, kind=MLP_SCORE_KIND, predict_texts=predict_mlp,
                   train_seconds=training_seconds, history=history, config=training_config,
                   test_scores=test_scores, test_ids=test_ids)

    # Find the chosen threshold and prepare training scores for the final report.
    experiment_name = base_name + MLP_RUN_SEPARATOR + RUN_ID
    experiment_metadata = RUNS[experiment_name]["meta"]
    selected_threshold = experiment_metadata["threshold"]
    training_scores = mlp_score(reduced_features[MLP_TRAIN_SPLIT])
    training_targets = Y[MLP_TRAIN_SPLIT]

    # Compare the default and selected thresholds without changing the shared result API.
    threshold_settings = [("default", MLP_DEFAULT_THRESHOLD),
                          ("validation_selected", selected_threshold)]
    training_rows = []
    for setting, threshold in threshold_settings:
        training_predictions = training_scores >= threshold
        training_metrics = metric_row(training_targets, training_predictions)
        metrics_row = {"setting": setting, "threshold": threshold, **training_metrics}
        training_rows.append(metrics_row)

    # Save small tables that the report writer can inspect without rerunning the model.
    training_metrics_path = OUT / MLP_TRAINING_METRICS_FILENAME
    training_history_path = OUT / MLP_HISTORY_FILENAME
    training_metrics_table = pd.DataFrame(training_rows)
    training_history_table = pd.DataFrame(history)
    training_metrics_table.to_csv(training_metrics_path, index=False)
    training_history_table.to_csv(training_history_path, index=False)

    # Share the exact reduced arrays with Gavin; include test arrays only in a final run.
    export_splits = MLP_ALL_SPLITS if FINAL_TEST else MLP_TRAINING_SPLITS
    export_label_names = np.asarray(LABEL_NAMES, dtype=str)
    export_data_signature = np.asarray(DATA_SIGNATURE)
    for split in export_splits:
        export_filename = MLP_REDUCED_FILENAME_TEMPLATE.format(split=split)
        export_path = OUT / export_filename
        split_features = reduced_features[split]
        split_targets = Y[split]
        split_ids = frames[split].id.tolist()
        export_ids = np.asarray(split_ids, dtype=str)

        # Keep feature rows, binary targets, IDs, and label order together in each file.
        np.savez_compressed(export_path, X=split_features, Y=split_targets,
                            ids=export_ids, label_names=export_label_names,
                            data_signature=export_data_signature)

    print(f"MLP fit and reload check: {training_seconds:.1f}s. Shared charts and export cells are ready.")
else:
    print("MLP not run. Enable RUN_MLP when ready; project requires the neural model.")

if RUN_REDUCED_LR:
    # The personal neural notebook does not import the separate linear-model workspace.
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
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
