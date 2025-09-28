# Author: Jonathan Renusch
# Date: 24-04-2025
executable  = ConfigRun.sh
+JobFlavour  = "nextweek"
request_gpus = 1
Arguments    = $(ARGS)
requirements = regexp("A100", TARGET.GPUs_DeviceName)
output       = logs/output_file_single_run$(ProcId).output
error        = logs/error_file_single_run$(ProcId).log
log          = logs/job_single_run$(ProcId).log
batch_name = ConfigRun

+WantIO = true

queue