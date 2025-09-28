# Author: Jonathan Renusch
# Date: 24-04-2025
executable  = create_conda_env.sh
+JobFlavour  = "workday"
output       = logs/output_creating_env$(ProcId).output
error        = logs/error_creating_env$(ProcId).log
log          = logs/job_creating_env$(ProcId).log
batch_name = creating_env

queue


