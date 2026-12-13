#!/usr/bin/env bash
#
# Re-run inference for all six architectures and regenerate the
# architecture-comparison and time-evolution figures, plus the inference
# timings for paper 2's Table 7.
#
#   sbatch inference_rerun.sbatch
#
# This replaces the LaTeX trim/clip workaround currently used to hide the
# parameter titles on those figures: plot_inference_profiles() and
# plot_inference_time_evolution() no longer draw the titles at all, and now
# apply the same fixed y-ranges as the rest of the profile figures. Once the
# new PDFs are in place, the "trim=0 0 0 110, clip," must be removed from the
# \includegraphics calls in paper 2 -- see REVIEW_NOTES.md.
#
# Note: this is inference only, not training. It reads the pretrained models
# and produces figures; no model is modified. It is deterministic -- the CVAE
# decoder is driven with a zero latent vector rather than a random sample, so
# the curves reproduce exactly.
#
# It is short (minutes, not hours) and could equally be run interactively.

#SBATCH --job-name=mlrt-inference
# SITE-SPECIFIC: partition and gres names below are those of the cluster the
# paper measurements were taken on; replace them with your own. --gres pins the
# GPU model explicitly so the job cannot land on anything but an RTX 3090,
# whichever partition it comes from.
#SBATCH --partition=3090,3090_risk
#SBATCH --gres=gpu:nvidia_geforce_rtx_3090:1
#SBATCH --exclusive
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=mlrt-inference-%j.out
#SBATCH --error=mlrt-inference-%j.err

set -euo pipefail

# ----------------------------- edit these ----------------------------------
BUNDLE=${BUNDLE:-$HOME/mlrt_cluster_bundle}
IMAGE=$BUNDLE/apptainer/mlrt.sif     # the FULL image: this one plots, so it needs LaTeX
# ---------------------------------------------------------------------------

# Resolve to a canonical absolute path. If $HOME is a symlink into one of the
# site filesystems, the symlinked form may not exist inside the container even
# though the target does; realpath sidesteps that.
BUNDLE=$(realpath "$BUNDLE")

# Results go to their own directory, NOT into etc/, which is rsync'd from the
# laptop and so is one "rsync --delete" away from losing them.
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
echo "job  : ${SLURM_JOB_ID:-interactive}    node: $(hostname)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || true
echo "date : $(date -Is)"
echo "=============================================================="

# --exclusive matters here too: the inference timings in Table 7 are the whole
# point of the run, and they are as sensitive to a co-scheduled job as the
# training timings were.

echo "==> preflight"
preflight "$BUNDLE/src/inference.py" "$BUNDLE/paper_data/pretrained_models"
echo

apptainer exec --nv --env MKL_THREADING_LAYER=GNU "$IMAGE" bash -lc '
    cd "'"$BUNDLE"'/src"
    python - <<PY
import os.path as osp
from inference import inference_main, inference_time_evolution
from common.settings import PRETRAINED_MODELS_DIR

paper_data = "../paper_data/"
models     = ["MLP", "CVAE", "CGAN", "LSTM", "CMLP", "CLSTM"]
pmd        = osp.join(paper_data, PRETRAINED_MODELS_DIR)

# measure_time=True fills in the inference times for paper 2 Table 7
inference_main(paper_data_directory=paper_data,
               pretrained_models_dir=pmd,
               models_to_use=models,
               measure_time=True)

inference_time_evolution(paper_data_directory=paper_data,
                         pretrained_models_dir=pmd,
                         models_to_use=models,
                         measure_time=False)
PY
'

# ---------------------------------------------------------------------------
# Collect every figure the step above produced into $RESULTS/figures/.
#
# Two reasons, both learned the hard way:
#
#  1. inference_time_evolution() writes its plots to the CURRENT directory,
#     which is $BUNDLE/src. If you mirror the source tree to the cluster with
#     'rsync --delete', the next push removes them as "not present locally".
#  2. inference_main() writes into paper_data/arch_comparison/inference_plots/,
#     which is easy to miss when copying results/ back from the cluster.
#
# Copying (not moving) into results/ puts everything the job produced in the
# one directory that needs copying back, and leaves the originals alone.
# ---------------------------------------------------------------------------
echo
echo "==> collecting figures into $RESULTS/figures"
mkdir -p "$RESULTS/figures"
found=0
for src_pdf in "$BUNDLE"/src/*.pdf \
               "$BUNDLE"/paper_data/arch_comparison/inference_plots/*.pdf; do
    [ -e "$src_pdf" ] || continue
    cp -p -- "$src_pdf" "$RESULTS/figures/"
    echo "    $(basename "$src_pdf")"
    found=$((found + 1))
done
echo "    $found figure(s) collected"


# ---------------------------------------------------------------------------
# Throughput sweep.
#
# The Table 7 numbers above are batch-of-one latencies: at that size the models
# cannot occupy the GPU and what is measured is launch and dispatch overhead,
# which depends more on the PyTorch version than on the card. That is the right
# number to set against a single serial STARDUST run, but it is not the number
# that answers "how long to build a catalogue" or "could this run inside a 3-D
# simulation". Both of those are throughput at large batch.
# ---------------------------------------------------------------------------
echo
echo "==> throughput sweep"
apptainer exec --nv --env MKL_THREADING_LAYER=GNU "$IMAGE" \
    python "$BUNDLE/etc/inference_batch_sweep.py" \
        --pretrained "$BUNDLE/paper_data/pretrained_models" \
        --batches 1,8,64,512,4096,32768,262144 \
        --out "$RESULTS/batch_sweep.json"

echo
echo "=============================================================="
echo "figures : $BUNDLE/paper_data/arch_comparison/inference_plots/"
echo "sweep   : $RESULTS/batch_sweep.json"
echo
echo "Copy both back to regenerate the inference figures and the throughput table."
echo "=============================================================="
