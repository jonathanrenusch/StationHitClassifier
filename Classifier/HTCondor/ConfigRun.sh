#!/bin/bash

# Author: Jonathan Renusch
# Date: 24-04-2025

# Default values for arguments
c="None"

# Parse arguments
while getopts c: flag
do
    case "${flag}" in
        c) c=${OPTARG};;
    esac
done

export COMET_API_KEY=<YOUR_COMET_API_KEY>

source <path/to/your/conda>/bin/activate

echo "Config Path $c"

nvidia-smi 

conda activate <path/to/your/conda_envs>/torch_env/

cd <path/to>/MuonBucketClassifier

python -m Classifier.train_binary_GNN -ct $c 

conda deactivate