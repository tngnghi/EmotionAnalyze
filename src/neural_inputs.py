"""Read the optional shared data export without guessing its label mapping."""

import json
from pathlib import Path


TEAM_SPLITS = ("train", "validation", "test")
TEAM_LABEL_COUNT = 28
TEAM_LABEL_NAMES_FILENAME = "label_names.json"
TEAM_REQUIRED_FIELDS = ("id", "text", "labels")


def load_team_frames(directory, label_names):
    """Load train/validation/test JSONL rows: id, text, and official label indices."""
    import pandas as pd

    # The shared model uses the official fixed 28-label order, including neutral.
    data_directory = Path(directory).expanduser().resolve()
    valid_label_order = len(label_names) == TEAM_LABEL_COUNT and len(set(label_names)) == TEAM_LABEL_COUNT
    if not valid_label_order:
        raise ValueError("Expected the shared 28-label order.")

    # A supplied mapping must agree exactly; a missing file uses the documented order.
    names_path = data_directory / TEAM_LABEL_NAMES_FILENAME
    if names_path.exists():
        supplied_names = json.loads(names_path.read_text(encoding="utf-8"))
        if supplied_names != list(label_names):
            raise ValueError("label_names.json differs from the shared official label order.")

    frames = {}
    for split in TEAM_SPLITS:
        # JSONL preserves label arrays and string IDs, including leading zeros.
        split_path = data_directory / f"{split}.jsonl"
        if not split_path.is_file():
            raise FileNotFoundError(f"Missing shared split: {split_path}")
        records = []
        for line_number, line in enumerate(split_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{split_path.name}:{line_number}: invalid JSON.") from error

            # Reject incomplete or ambiguous records before the shared encoder runs.
            has_fields = isinstance(record, dict) and all(field in record for field in TEAM_REQUIRED_FIELDS)
            if not has_fields:
                raise ValueError(f"{split_path.name}:{line_number}: expected id, text, labels.")
            identifier, text, labels = record["id"], record["text"], record["labels"]
            valid_id = isinstance(identifier, str) and bool(identifier.strip())
            valid_text = isinstance(text, str) and bool(text.strip())
            if not valid_id or not valid_text:
                raise ValueError(f"{split_path.name}:{line_number}: id/text must be nonempty strings.")

            # Class IDs are integers, not one-hot bits, strings, or rounded numbers.
            has_labels = isinstance(labels, list) and bool(labels)
            if not has_labels:
                raise ValueError(f"{split_path.name}:{line_number}: labels must be a nonempty list.")
            valid_indices = all(type(label) is int and 0 <= label < TEAM_LABEL_COUNT for label in labels)
            if not valid_indices or len(set(labels)) != len(labels):
                raise ValueError(f"{split_path.name}:{line_number}: use distinct integer label IDs 0-27.")
            records.append({"id": identifier, "text": text, "labels": labels})

        # Leave normalization, duplicate checks, encoding, and hashing to shared data.py.
        if not records:
            raise ValueError(f"{split_path.name}: split contains no examples.")
        frames[split] = pd.DataFrame.from_records(records)
    return frames
