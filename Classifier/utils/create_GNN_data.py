"""
This script gives an example of how to create a dataset for the GNN, by merging one 
root file with measurements and one root file with simulation data. 
The following split is used: 
- 60% training
- 20% validation
- 20% test
All the data is being shuffled and split into a training, validation and test set.
Final Data will be saved in the Pytorch format .pt. 

A small dataset is also created for testing purposes, which is 5% of the original dataset
for debugging purposes.
The small dataset is also split into training, validation and test set with the same ratio as the original dataset.

Author: Jonathan Renusch
Date: 2025-15-04
"""

from sklearn.model_selection import train_test_split

import random
from Classifier.data.MuonSpDataset import MuonSpDataset

# Definde some maximum number of buckets, for debugging
max_buckets = None

file_path = "<path/to/your/data/Measurements.root:SomeTree>"

meas = MuonSpDataset(root_file=file_path, max_buckets=max_buckets)


meas._load_data()

file_path = "<path/to/your/data/Simulation.root:SomeTree>"
sim = MuonSpDataset(root_file=file_path, max_buckets=max_buckets)

sim._load_data()

dataset = MuonSpDataset()
data_list = meas.data_list + sim.data_list

random.shuffle(data_list)

dataset.data_list = data_list

print("Merged Set saved!")

# Small datasets for test training:

max_events = int(len(dataset.data_list) * 0.05)
datalist = dataset.data_list
random.shuffle(datalist)

Train_list, TestVal_list = train_test_split(datalist[:max_events], train_size=0.6, shuffle=True)

print("split into train and test")

Test_list, Val_list = train_test_split(TestVal_list, train_size=0.5, shuffle=True)

ptpath_train = "<path/to/your/data/trainset_reduced.pt>"
train_dataset = MuonSpDataset()
train_dataset.data_list = Train_list
train_dataset.save(ptpath_train)
print("Train dataset reduced small saved!")

ptpath_test = "<path/to/your/data/testset_reduced.pt>"
test_dataset = MuonSpDataset()
test_dataset.data_list = Test_list
test_dataset.save(ptpath_test)
print("Test dataset reduced small saved!")

ptpath_val = "<path/to/your/data/validset_reduced.pt>"
val_dataset = MuonSpDataset()
val_dataset.data_list = Val_list
val_dataset.save(ptpath_val)
print("Validation dataset reduced small saved!")

Train_list, TestVal_list = train_test_split(data_list, train_size=0.6, shuffle=True)

print("split into train and test")

Test_list, Val_list = train_test_split(TestVal_list, train_size=0.5, shuffle=True)

ptpath_train = "<path/to/your/data/trainset.pt>"
train_dataset = MuonSpDataset()
train_dataset.data_list = Train_list
train_dataset.save(ptpath_train)
print("Train dataset saved!")

ptpath_test = "<path/to/your/data/testset.pt>"
test_dataset = MuonSpDataset()
test_dataset.data_list = Test_list
test_dataset.save(ptpath_test)
print("Test dataset saved!")

ptpath_val = "<path/to/your/data/validset.pt>"
val_dataset = MuonSpDataset()

val_dataset.data_list = Val_list
val_dataset.save(ptpath_val)
print("Validation dataset saved!")
