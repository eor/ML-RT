#!/usr/bin/env bash
#
# Measure the per-epoch training cost of every ML-RT architecture on one GPU.
#
#   sbatch benchmark_epoch_times.sbatch
#
# Edit REPO, DATA and IMAGE below, then submit. Results land in
# $REPO/etc/epoch_times.json plus a human-readable table in the SLURM log.
#
# ---------------------------------------------------------------------------
# Why --exclusive.
#
# The point of re-measuring is to get numbers that are not contaminated by GPU
# contention: the original runs were spread over machines shared with other
# jobs, so the timings recorded then are not comparable between architectures. --gres already gives
# exclusive use of the GPU, but a co-scheduled job on the same node still
# competes for CPU, memory bandwidth and PCIe, all of which affect the data
# loader and the Python loop. On a busy cluster --exclusive will queue longer;
# if that is a problem, drop it and rely on the residual column in the output,
# which flags any configuration whose timings did not scale linearly.
# ---------------------------------------------------------------------------

#SBATCH --job-name=mlrt-epoch-times
# SITE-SPECIFIC: partition and gres names below are those of the cluster the
# paper measurements were taken on; replace them with your own. --gres pins the
# GPU model explicitly so the job cannot land on anything but an RTX 3090,
# whichever partition it comes from.
#SBATCH --partition=3090,3090_risk
#SBATCH --gres=gpu:nvidia_geforce_rtx_3090:1
#SBATCH --exclusive
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=mlrt-epoch-times-%j.out
#SBATCH --error=mlrt-epoch-times-%j.err

# ---------------------------------------------------------------------------
# On 3090 vs 3090_risk.
#
# The script appends every measurement to a .jsonl sidecar as it completes and
# --resume skips whatever is already there, so an eviction costs at most the
# configuration in flight. Together with --requeue that makes the risk queue
# safe to use: if the node owner reclaims the node, SLURM requeues the job and
# it carries on from where it stopped.
#
# So: use 3090_risk to get started sooner. Change --partition above to
# 3090_risk and nothing else needs to change. Use the plain 3090 partition if
# you would rather wait and not think about it.
# ---------------------------------------------------------------------------

set -euo pipefail

# ----------------------------- edit these ----------------------------------
# Absolute host paths. They are used verbatim inside the container.
BUNDLE=${BUNDLE:-$HOME/mlrt_cluster_bundle}
DATA=$BUNDLE/data/053_data_set
IMAGE=$BUNDLE/apptainer/mlrt.sif
# mlrt-slim.sif also works here and builds faster -- the benchmark runs with
# --no-analysis and never plots, so it does not need the LaTeX layer.
# ---------------------------------------------------------------------------

# Resolve to a canonical absolute path. If $HOME is a symlink into one of the
# site filesystems, the symlinked form may not exist inside the container even
# though the target does; realpath sidesteps that.
BUNDLE=$(realpath "$BUNDLE")
DATA=$(realpath "$DATA")

# Results go to their own directory, NOT into etc/. etc/ is a code directory
# that gets rsync'd from the laptop, so anything written there is one
# "rsync --delete" away from being destroyed.
RESULTS=$BUNDLE/results
mkdir -p "$RESULTS"

# ---------------------------------------------------------------------------
# No -B bind mounts here, deliberately.
#
# This cluster has "user bind control" disabled, so apptainer silently ignores
# -B and prints only a warning. Anything referenced by a bind path would then
# be missing inside the container. Instead we use the real host paths directly,
# which works as long as everything lives under a filesystem the administrators
# already mount into containers -- $HOME, typically.
#
# The preflight below checks that from inside the container before doing any
# work, so a misplaced bundle fails immediately with a clear message rather
# than three hours in.
# ---------------------------------------------------------------------------
preflight () {   # preflight <path> [<path> ...]
    local missing=0 p
    for p in "$@"; do
        if apptainer exec "$IMAGE" test -e "$p"; then
            echo "    visible in container: $p"
        else
            echo "    NOT VISIBLE in container: $p"; missing=1
        fi
    done
    if [ "$missing" -ne 0 ]; then
        cat <<'MSG'

!! The container cannot see the path(s) above.

   User bind mounts are disabled on this cluster, so the bundle has to sit on a
   filesystem the administrators already mount into containers. Move it under
   $HOME or another site-mounted filesystem and update the paths above.

   To see what is mounted by default:
     apptainer exec IMAGE cat /proc/mounts | awk '{print $2}' | sort -u
MSG
        exit 1
    fi
}


echo "=============================================================="
echo "job            : ${SLURM_JOB_ID:-interactive}"
echo "node           : $(hostname)"
echo "date           : $(date -Is)"
echo "=============================================================="

# Record exactly what this was measured on -- the numbers are meaningless
# without it, and the paper needs to name the hardware.
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
echo "cpu            : $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | xargs)"
echo "cpus allocated : ${SLURM_CPUS_PER_TASK:-?}"
echo

# ---------------------------------------------------------------------------
# Keep the scratch on node-local disk, namespaced by user and job.
#
# benchmark_epoch_times.py stages each training run under tempfile.mkdtemp(),
# which honours $TMPDIR, and the training loop writes a multi-MB checkpoint
# every time the validation loss improves. On a network filesystem those writes
# land inside the measured wall clock and are slow and variable -- they would
# show up as a bad residual and be mistaken for GPU contention.
#
# /scratch is node-local. We create /scratch/$USER/$SLURM_JOB_ID rather than
# using the bare /scratch/$SLURM_JOB_ID so that anything left behind is
# obviously ours, and we remove it on exit. The trap fires on a normal finish
# and on the SIGTERM that precedes an eviction, so a requeued job does not
# accumulate directories. Nothing of value lives here -- results and run logs
# go to durable storage -- so losing it is always safe.
# ---------------------------------------------------------------------------
# OWNED_SCRATCH is set only if we create the directory ourselves. The cleanup
# trap keys off that, never off TMPDIR: an earlier version trapped on TMPDIR,
# and on a node where /scratch is not writable TMPDIR was already /tmp, so the
# trap became "rm -rf /tmp". The case guard is a second line of defence.
OWNED_SCRATCH=""
if [ -d /scratch ] && [ -w /scratch ]; then
    candidate="/scratch/$USER/${SLURM_JOB_ID:-interactive.$$}"
    if mkdir -p "$candidate" 2>/dev/null; then
        OWNED_SCRATCH="$candidate"
        export TMPDIR="$OWNED_SCRATCH"
    fi
fi

cleanup_scratch () {
    case "${OWNED_SCRATCH:-}" in
        /scratch/*/*) rm -rf -- "$OWNED_SCRATCH" ;;
        *)            : ;;   # not ours, or not where we expect: leave it alone
    esac
}
trap cleanup_scratch EXIT INT TERM

if [ -n "$OWNED_SCRATCH" ]; then
    echo "scratch        : $TMPDIR  (node-local, ours, removed on exit)"
else
    echo "scratch        : ${TMPDIR:-/tmp}  (pre-existing, left alone)"
fi
echo

echo "==> preflight"
preflight "$BUNDLE/etc/benchmark_epoch_times.py" "$DATA/data_parameters.npy"
echo

apptainer exec --nv --env MKL_THREADING_LAYER=GNU "$IMAGE" \
    python "$BUNDLE/etc/benchmark_epoch_times.py" \
        --data-dir "$DATA" \
        --resume \
        --out "$RESULTS/epoch_times.json"

echo
echo "=============================================================="
echo "finished: $(date -Is)"
echo "results : $RESULTS/epoch_times.json"
echo "          (incremental: $RESULTS/epoch_times.jsonl)"
echo "          (run logs   : $RESULTS/epoch_times_logs/)"
echo "=============================================================="
