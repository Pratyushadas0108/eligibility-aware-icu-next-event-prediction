from pathlib import Path
from collections import OrderedDict
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

ID_FIELDS = {
    "feature_ids", "event_type_ids", "source_ids",
    "unit_ids", "category_ids"
}

class CorrectionSequenceDataset(Dataset):
    def __init__(self, sequence_directory, target_file, split, cache_size=2):
        directory = Path(sequence_directory)
        self.fields = json.loads(
            (directory / "encoding_protocol.json").read_text()
        )["model_event_fields"]

        assert not {
            "stay_id", "subject_id", "history", "candidate_mask",
            "next_event_label", "source_event_id"
        }.intersection(self.fields)

        with np.load(target_file, allow_pickle=False) as z:
            target_ids = np.asarray(z["stay_ids"], dtype=np.int64)
            valid = np.asarray(z["next_event_valid_mask"]).astype(bool)
            target_labels = np.asarray(z["next_event_label"], dtype=np.int64)

        assert len(np.unique(target_ids)) == len(target_ids)
        self.labels_by_id = {
            int(stay): int(label)
            for stay, label in zip(target_ids[valid], target_labels[valid])
        }
        assert set(self.labels_by_id.values()).issubset({0, 1, 2, 3})

        manifest = pd.read_csv(directory / "sequence_manifest.csv")
        manifest = manifest.loc[manifest["split"].eq(split)].sort_values("group")
        self.shards = list(manifest.itertuples(index=False))
        self.entries = []
        all_ids = []

        # Traverse shard-by-shard for validation efficiency.
        # Labels are looked up by ID, not by positional assumptions.
        for shard_number, entry in enumerate(self.shards):
            with np.load(entry.path, allow_pickle=False) as z:
                ids = np.asarray(z["stay_ids"], dtype=np.int64)
            all_ids.extend(ids.tolist())
            for local_number, stay in enumerate(ids):
                if int(stay) in self.labels_by_id:
                    self.entries.append((shard_number, local_number, int(stay)))

        assert len(all_ids) == len(target_ids)
        assert len(set(all_ids)) == len(all_ids)
        assert set(all_ids) == set(target_ids.tolist())
        assert len(self.entries) == len(self.labels_by_id)

        self.cache_size = cache_size
        self.cache = OrderedDict()
        self.verified_shards = set()

    def __len__(self):
        return len(self.entries)

    def _load(self, shard_number):
        if shard_number in self.cache:
            self.cache.move_to_end(shard_number)
            return self.cache[shard_number]

        entry = self.shards[shard_number]
        path = Path(entry.path)
        if shard_number not in self.verified_shards:
            assert hashlib.sha256(path.read_bytes()).hexdigest() == entry.sha256
            self.verified_shards.add(shard_number)

        with np.load(path, allow_pickle=False) as z:
            arrays = {
                field: z[field] for field in
                self.fields + ["stay_ids", "offsets", "sequence_lengths"]
            }
        self.cache[shard_number] = arrays
        while len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return arrays

    def __getitem__(self, index):
        shard_number, local_number, stay = self.entries[index]
        arrays = self._load(shard_number)
        assert int(arrays["stay_ids"][local_number]) == stay
        start, stop = arrays["offsets"][local_number:local_number + 2]
        length = int(stop - start)
        assert length == int(arrays["sequence_lengths"][local_number])
        assert 1 <= length <= 512

        inputs = {}
        for field in self.fields:
            dtype = torch.long if field in ID_FIELDS else torch.float32
            inputs[field] = torch.as_tensor(
                arrays[field][int(start):int(stop)].copy(), dtype=dtype
            )
        return {
            "inputs": inputs,
            "label": self.labels_by_id[stay],
            "audit_stay_id": stay,
            "length": length,
        }

def correction_collate(items):
    assert items
    fields = list(items[0]["inputs"])
    lengths = torch.tensor([item["length"] for item in items], dtype=torch.long)
    maximum = int(lengths.max())
    inputs = {}
    for field in fields:
        first = items[0]["inputs"][field]
        padded = torch.zeros((len(items), maximum), dtype=first.dtype)
        for row, item in enumerate(items):
            padded[row, :item["length"]] = item["inputs"][field]
        inputs[field] = padded

    inputs["valid_event_mask"] = (
        torch.arange(maximum)[None, :] < lengths[:, None]
    )
    return {
        "inputs": inputs,
        "labels": torch.tensor([item["label"] for item in items], dtype=torch.long),
        "audit_stay_ids": torch.tensor(
            [item["audit_stay_id"] for item in items], dtype=torch.long
        ),
        "lengths": lengths,
    }
