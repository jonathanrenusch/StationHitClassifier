"""
This script gives an example of how to create normalization statistics
for the MuonSpDataset.

Author: Davide Di Croce
Date: 2025-15-04
"""

from Classifier.data.MuonSpDataset import MuonSpDataset
import numpy as np

dataset_desc = "<path/to/your/dataset>/data/muon_sp_FCG_6vars_all"

dataset = MuonSpDataset.load_dataset_parts(dataset_desc, "train")
data_list = dataset.data_list

normalization_file = f"<path/to/your/dataset>/data/norm_stats.npy"
variables_to_normalize = {
    "localPositionX": 0,
    "localPositionY": 1,
    "localPositionZ": 2,
    "id_stationIndex": 3,
    "driftR": 4,
    "relative_layer": 5,
}

data_values = {var: [] for var in variables_to_normalize}  # type: ignore

for data in data_list:
    features = data["features"].numpy()
    for var, idx in variables_to_normalize.items():
        data_values[var].extend(features[:, idx])

normalization_stats = {
    var: {
        "mean": np.mean(data_values[var]),
        "std": np.std(data_values[var]),
        "q3": np.percentile(data_values[var], 75),
        "q1": np.percentile(data_values[var], 25),
        "min": np.min(data_values[var]),
        "max": np.max(data_values[var]),
    }
    for var in variables_to_normalize
}

np.save(normalization_file, normalization_stats)
print(f"Normalization statistics saved to {normalization_file}")
