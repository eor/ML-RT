# Timing measurements

Raw measurements behind the timing tables and the speed-up figures quoted in both papers.

| File | Produced by | Used for |
|------|-------------|----------|
| `epoch_times.json` | `etc/benchmark_epoch_times.py` | training time per epoch, all architectures and loss functions |
| `batch_sweep.json` | `etc/inference_batch_sweep.py` | inference throughput and peak device memory as a function of batch size |
| `stardust/serial_1workers_shard0.json` | `etc/stardust_timing/run_stardust_timing.py` | cost of a single STARDUST profile (20 parameter vectors, one solver per core) |
| `stardust/parallel_{4,16,64}workers.json` | `etc/stardust_timing/run_stardust_timing.py` | STARDUST throughput when many solvers share one node |

The single-profile inference latencies are printed by `src/inference.py`.

## Hardware

* Neural networks: one NVIDIA RTX 3090 (24 GB), exclusive access to the node.
* STARDUST: one AMD EPYC 7543 node (64 cores), GCC 11.3, GSL 2.7, Boost 1.79.

## Method in brief

* **Training.** Each configuration is trained for 1, 6 and 11 epochs (1, 3 and 5 for the recurrent
  models) with the hyper-parameters of the corresponding production run, and `t(n) = t_setup + n t_epoch`
  is fitted. The residual of the fit is recorded for every configuration.
* **Inference.** Following Geifman (2020): the model is on the device, the device is warmed up
  for two seconds, and CUDA events are used so that asynchronous execution is accounted for.
* **STARDUST.** The parameter vectors are drawn uniformly at random, without replacement, from the
  test set (seed 42). Wall-clock time and peak resident memory are recorded per profile.

The SLURM job files used for these runs are in `etc/slurm/`, the container recipes in `apptainer/`.
Partition and module names in the job files are site-specific and will need adapting.
