"""
MuonSpDataset.py
This module defines the MuonSpDataset class, which is used to load and process
data from ROOT files into a format suitable for training graph neural networks.
The dataset is designed for use with the Muon system in the ATLAS experiment at CERN.

Author: Davide Di Croce, Johannes Junggeburth & Jonathan Renusch.
Date: 2025-15-04

"""

import torch, uproot
import torch
from torch.utils.data import Dataset
from tqdm import tqdm
import pickle, gzip, os, glob
from concurrent.futures import ThreadPoolExecutor


class MuonSpDataset(Dataset):
    def __init__(
        self, root_file: str | None = None, max_buckets: int | None = None, isMC: bool = False
    ):
        """
        Args:
            root_file (str): Path to the ROOT file.
            max_buckets (int): Maximum number of buckets to load.
            isMC (bool): Flag to indicate if the dataset is from Monte Carlo simulation.
        """
        self.root_file = root_file
        self.max_buckets = max_buckets
        self.isMC = isMC
        self.data_list: list[dict[str, torch.Tensor]] = []
        self.required_branches = [
            "bucket_spacePoints",
            "bucket_min",
            "bucket_max",
            "bucket_layers",
            "localPositionX",
            "localPositionY",
            "localPositionZ",
            "id_stationIndex",
            "driftR",
            "Layer",
            "sp_seg_matching",
            "trueLabel",
        ]

    def _load_data(self):
        print("Loading data...")
        tree = uproot.open(self.root_file)
        print(f"Working file: {self.root_file}")
        self.tree_dict = {}
        for var in tqdm(self.required_branches, desc="reading tree"):
            if self.max_buckets is not None:
                if tree[var].num_entries > self.max_buckets:
                    print(f"Limiting {var} to {self.max_buckets} entries")
                    self.tree_dict[var] = tree[var].array(
                        library="np", entry_start=0, entry_stop=self.max_buckets
                    )
                else:
                    print(f"Loading all entries for {var}")
                    self.tree_dict[var] = tree[var].array(library="np")
            else:
                print(f"Loading all entries for {var}")
                self.tree_dict[var] = tree[var].array(library="np")

        print("Building graphs...")
        for idx in tqdm(range(len(self.tree_dict["Layer"])), desc="processing graphs"):
            if (
                self.tree_dict["bucket_spacePoints"][idx] == 0
                and len(self.tree_dict["localPositionX"][idx]) == 0
            ):
                continue

            num_points = len(self.tree_dict["localPositionX"][idx])
            if num_points < 2:
                continue

            features = []
            labels = []
            edge_index = []

            bucket_size = self.tree_dict["bucket_max"][idx] - self.tree_dict["bucket_min"][idx]
            if bucket_size == 0:
                continue

            for i in range(num_points):
                # neighbors = 0

                sp_seg = self.tree_dict["sp_seg_matching"][idx][i]

                if self.isMC:
                    label = self.tree_dict["trueLabel"][idx][i]
                else:
                    if not sp_seg:
                        label = 0
                    elif len(sp_seg) > 0:
                        label = 1
                    else:
                        label = -1
                        print(f"Skipping entry {i} with label {label}")
                        continue

                relative_layer = (
                    self.tree_dict["Layer"][idx][i] / self.tree_dict["bucket_layers"][idx]
                )

                for j in range(num_points):
                    if i == j:
                        continue
                    edge_index.append([i, j])

                features.append(
                    [
                        self.tree_dict["localPositionX"][idx][i],
                        self.tree_dict["localPositionY"][idx][i],
                        self.tree_dict["localPositionZ"][idx][i],
                        self.tree_dict["id_stationIndex"][idx][i],
                        self.tree_dict["driftR"][idx][i],
                        relative_layer,
                    ]
                )
                labels.append(label)

            features = torch.tensor(features, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.float32)
            edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()

            if edge_index.numel() == 0:
                edge_index = torch.tensor([[0], [0]], dtype=torch.long)

            assert (
                edge_index.max() < num_points
            ), f"Out-of-bounds edge index: {edge_index.max()} >= {num_points}"
            assert edge_index.min() >= 0, f"Negative edge index: {edge_index.min()}"

            self.data_list.append(
                {"features": features, "labels": labels, "edge_index": edge_index}
            )

        return self.data_list

    def save(self, file_path, part_size: int = 2500000, split_threshold: int = 2500000):
        """Save the dataset. If large, save in parts."""
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        if len(self.data_list) > split_threshold:
            base_path = file_path.removesuffix(".pt")  # strip .pt if present
            num_parts = (len(self.data_list) + part_size - 1) // part_size
            for i in range(num_parts):
                part = self.data_list[i * part_size : (i + 1) * part_size]
                part_path = f"{base_path}_part{i}.pt"
                torch.save(part, part_path, pickle_protocol=4)
                print(f"Saved part {i} with {len(part)} entries to {part_path}")
        else:
            torch.save(self.data_list, file_path, pickle_protocol=4)
            print(f"Saved full dataset to {file_path}")

    def __getitem__(self, idx):
        if isinstance(idx, slice):  # Handle slicing
            return [self.data_list[i] for i in range(*idx.indices(len(self)))]
        data = self.data_list[idx]
        return {
            "features": data["features"],
            "edge_index": data["edge_index"],
            "labels": data["labels"],
        }

    def __len__(self):
        return len(self.data_list)

    @staticmethod
    def load(
        file_path, map_location: torch.device | str | None = torch.device("cpu")
    ) -> "MuonSpDataset":
        """Load the dataset from a file."""
        data_list = torch.load(file_path, map_location=map_location, weights_only=False)
        dataset = MuonSpDataset.__new__(MuonSpDataset)
        dataset.data_list = data_list
        return dataset

    @staticmethod
    def load_dataset_parts(base_path, prefix, map_location="cpu") -> "MuonSpDataset":
        """Parallel-load all parts and return full dataset."""
        print("This is base path:", base_path)
        part_files = sorted(glob.glob(f"{base_path}_{prefix}_part*.pt"))
        if not part_files:
            raise FileNotFoundError(f"No part files found for {base_path}_{prefix}_part*.pt")

        def load_part(path):
            return torch.load(path, map_location=map_location, weights_only=False)

        with ThreadPoolExecutor() as executor:
            parts = list(executor.map(load_part, part_files))

        full_data = [item for part in parts for item in part]
        dataset = MuonSpDataset.__new__(MuonSpDataset)
        dataset.data_list = full_data
        print(f"Loaded {len(part_files)} parts, total {len(full_data)} entries.")
        return dataset
