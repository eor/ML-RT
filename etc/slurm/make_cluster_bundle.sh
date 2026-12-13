#!/usr/bin/env bash
#
# Stage everything the cluster jobs need into one directory and tar it up.
#
#   ./make_cluster_bundle.sh                    # GPU jobs (benchmark + inference)
#   ./make_cluster_bundle.sh --with-stardust    # also the CPU STARDUST timing job
#   ./make_cluster_bundle.sh --stardust-only    # ONLY the CPU job, for a CPU cluster
#   ./make_cluster_bundle.sh --no-tar           # leave the staging dir, skip the tarball
#
# --stardust-only produces mlrt_stardust_bundle{,.tar}, a few hundred kB rather
# than 2.3 GB: the STARDUST timing script imports nothing from src/ (stdlib plus
# STARDUST's own sed package), and the CPU job needs neither the pretrained
# models, the training set, nor the Apptainer image. Use it for the CPU cluster
# instead of shipping the GPU bundle there.
#
# Produces ./mlrt_cluster_bundle/ and mlrt_cluster_bundle.tar (uncompressed --
# the payload is .npy float data, which does not compress meaningfully and
# would only cost time at both ends).
#
# Contents and why:
#   src/                      the training and inference code            ~0.4 MB
#   etc/                      benchmark, regeneration, timing scripts    ~0.1 MB
#   apptainer/mlrt.def        image recipe                               ~3   kB
#   requirements.txt          reference                                  ~1   kB
#   paper_data/production_runs/*/{log,config.dict}
#                             hyperparameters and best_epoch per run     ~27  kB
#   paper_data/pretrained_models/
#                             the trained models, for inference          ~415 MB
#   paper_data/arch_comparison/
#                             STARDUST reference profiles for comparison ~15  MB
#   data/053_data_set/        the 5 files the code opens                 ~1.9 GB
#
# Deliberately excluded (~6.5 GB):
#   data_Hprofiles.npy, data_Tprofiles.npy   legacy duplicates of HII/T that
#                                            nothing in the code opens
#   paper_data/production_runs/*/data_products   only needed to regenerate
#                                            figures, which happens locally
#   paper_data/production_runs.zip, src/output/, data/057_data_set/
#
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="${PWD}/mlrt_cluster_bundle"
WITH_STARDUST=0
STARDUST_ONLY=0
MAKE_TAR=1
NAME=mlrt_cluster_bundle

for a in "$@"; do
    case "$a" in
        --with-stardust) WITH_STARDUST=1 ;;
        --stardust-only) WITH_STARDUST=1; STARDUST_ONLY=1
                         NAME=mlrt_stardust_bundle
                         OUT="${PWD}/$NAME" ;;
        --no-tar)        MAKE_TAR=0 ;;
        *) echo "unknown option: $a"; exit 1 ;;
    esac
done

case "$OUT/" in
    "$REPO"/*)
        echo "Refusing to build the bundle inside the repository:"
        echo "    $OUT"
        echo "It would be swept into the next bundle by the rsync of etc/."
        echo "Run this from somewhere outside $REPO, e.g.:"
        echo "    cd ~ && $REPO/etc/slurm/$(basename "$0")"
        exit 1 ;;
esac

rm -rf "$OUT"
mkdir -p "$OUT"/{src,etc,apptainer,paper_data,data}

if [ "$STARDUST_ONLY" -eq 1 ]; then
    echo "==> CPU timing job only (no src/, no models, no training data)"
    mkdir -p "$OUT/etc/stardust_timing" "$OUT/etc/slurm"
    cp "$REPO/etc/stardust_timing/run_stardust_timing.py" "$OUT/etc/stardust_timing/"
    cp "$REPO/etc/slurm/stardust_timing.sbatch"           "$OUT/etc/slurm/"
else
echo "==> code"
rsync -a --exclude='__pycache__' --exclude='.DS_Store' --exclude='output/' \
      "$REPO/src/"        "$OUT/src/"
rsync -a --exclude='__pycache__' --exclude='.DS_Store' \
      --exclude='mlrt_cluster_bundle' --exclude='mlrt_cluster_bundle.tar' \
      --exclude='epoch_times.json*' --exclude='sd_timing_results' \
      "$REPO/etc/"        "$OUT/etc/"
cp "$REPO/apptainer/mlrt.def" "$OUT/apptainer/"
cp "$REPO/requirements.txt"   "$OUT/"

echo "==> run configs (log + config.dict only)"
rsync -a --prune-empty-dirs --include='*/' --include='log' --include='config.dict' \
      --exclude='*' "$REPO/paper_data/production_runs" "$OUT/paper_data/"

echo "==> pretrained models and STARDUST reference profiles"
rsync -a --exclude='.DS_Store' \
      "$REPO/paper_data/pretrained_models" "$REPO/paper_data/arch_comparison" \
      "$OUT/paper_data/"

echo "==> stripping macOS cruft"
# Finder scatters .DS_Store around, and BSD tar writes an AppleDouble "._name"
# companion for every file carrying extended attributes unless told not to.
# Both land on the cluster as junk. Remove the first, disable the second below.
find "$OUT" -name '.DS_Store' -delete
find "$OUT" -name '._*' -delete

echo "==> training data (the 5 files the code opens)"
mkdir -p "$OUT/data/053_data_set"
for f in data_HII_profiles.npy data_T_profiles.npy data_HeII_profiles.npy \
         data_HeIII_profiles.npy data_parameters.npy get_data.sh; do
    cp "$REPO/data/053_data_set/$f" "$OUT/data/053_data_set/"
done
fi   # end of the GPU-only payload

if [ "$WITH_STARDUST" -eq 1 ]; then
    echo "==> STARDUST scripts and one parameter file for the CPU timing job"
    SD="$(cd "$REPO/../STARDUST" 2>/dev/null && pwd || true)"
    if [ -z "$SD" ]; then
        echo "    !! STARDUST repository not found next to ML-RT, skipping."
    else
        mkdir -p "$OUT/stardust"
        rsync -a --exclude='__pycache__' --exclude='.DS_Store' \
              "$SD/scripts/sed_generator" "$SD/scripts/catalog" "$OUT/stardust/"
        # the CPU job samples its parameter vectors from the shared test set
        mkdir -p "$OUT/paper_data/production_runs/production_MLP_MSE_H/data_products"
        cp "$REPO/paper_data/production_runs/production_MLP_MSE_H/data_products/best_parameters_H_1536_epochs.npy" \
           "$OUT/paper_data/production_runs/production_MLP_MSE_H/data_products/"
        echo "    NOTE: the STARDUST binary is not included -- build it on the"
        echo "          CPU cluster from your STARDUST checkout (src/Makefile)."
    fi
fi

echo
echo "==> verifying"
FAIL=0
if [ "$STARDUST_ONLY" -eq 1 ]; then
  CHECK="etc/stardust_timing/run_stardust_timing.py
         etc/slurm/stardust_timing.sbatch
         paper_data/production_runs/production_MLP_MSE_H/data_products/best_parameters_H_1536_epochs.npy
         stardust/sed_generator"
else
  CHECK="src/mlp.py src/inference.py etc/benchmark_epoch_times.py \
         etc/slurm/benchmark_epoch_times.sbatch etc/slurm/inference_rerun.sbatch \
         apptainer/mlrt.def \
         paper_data/production_runs/production_MLP_MSE_H/log \
         paper_data/pretrained_models/best_model_H_MLP.pth.tar \
         data/053_data_set/data_HII_profiles.npy \
         data/053_data_set/data_parameters.npy"
fi
for f in $CHECK; do
    if [ -e "$OUT/$f" ]; then echo "    ok      $f"; else echo "    MISSING $f"; FAIL=1; fi
done
[ "$FAIL" -eq 0 ] || { echo; echo "!! bundle incomplete"; exit 1; }

echo
du -sh "$OUT" | awk '{print "==> staged: "$1"  in  '"$OUT"'"}'

if [ "$MAKE_TAR" -eq 1 ]; then
    echo "==> creating tarball (no compression: the payload is float .npy)"
    find "$OUT" -name '.DS_Store' -delete
    find "$OUT" -name '._*' -delete
    # COPYFILE_DISABLE stops BSD tar emitting AppleDouble ._ companions;
    # --no-xattrs stops the LIBARCHIVE.xattr warnings on GNU tar at the far end.
    COPYFILE_DISABLE=1 tar --no-xattrs \
        --exclude='.DS_Store' --exclude='._*' \
        -cf "$NAME.tar" -C "$(dirname "$OUT")" "$(basename "$OUT")"
    ls -lh "$NAME.tar" | awk '{print "==> "$9"  "$5}'
    echo "==> checking the tarball is clean"
    junk=$(tar -tf "$NAME.tar" | grep -cE '(^|/)(\._|\.DS_Store)' || true)
    if [ "$junk" -eq 0 ]; then echo "    no ._* or .DS_Store entries"; \
    else echo "    !! $junk junk entries still present"; exit 1; fi
fi

if [ "$STARDUST_ONLY" -eq 1 ]; then
cat <<EOF

Next, on the CPU cluster:
  scp $NAME.tar user@cpu-cluster:~/
  ssh user@cpu-cluster
  tar -xf $NAME.tar && cd $NAME

  # 1. get STARDUST and build it. The binary is deliberately not bundled:
  #    it must be compiled against the cluster's own compiler and libraries.
  git clone <your STARDUST remote> stardust_src
  cd stardust_src/src && make && cd -
  ls -l stardust_src/src/STARDUST        # confirm the binary exists

  # 2. the SED generator needs numpy, scipy AND matplotlib (sed/sed.py imports
  #    matplotlib.pyplot at module level). Prefer site modules if they exist:
  module avail SciPy-bundle ; module avail matplotlib
  #    ...and add them to MODULES in the sbatch. Only if unavailable:
  python -m venv venv && . venv/bin/activate && pip install numpy scipy matplotlib
  #    then set PYENV=". \$BUNDLE/venv/bin/activate" in the sbatch.

  # 3. point the job at both, at the top of etc/slurm/stardust_timing.sbatch:
  #      STARDUST_REPO=\$PWD/stardust_src
  #      BUNDLE=\$PWD
  #    note SD_EXE is \$STARDUST_REPO/src/STARDUST -- adjust if make puts it elsewhere.

  # 4. submit both passes. --array and --cpus-per-task are NOT optional.
  # parallel FIRST -- it is quick and reveals the per-profile cost:
  MODE=parallel N_SAMPLES=128 sbatch -p <part> --exclusive --nodes=1 --ntasks=1 \\
      --cpus-per-task=\$(nproc) --mem=0 --time=06:00:00 etc/slurm/stardust_timing.sbatch
  # then serial, --exclusive is REQUIRED or the measurement is contended.
  # --time = (N_SAMPLES / array tasks) x median runtime from above x 1.5
  MODE=serial N_SAMPLES=40 sbatch -p <part> --exclusive --array=0-1 --ntasks=1 \\
      --cpus-per-task=1 --mem=0 --time=12:00:00 etc/slurm/stardust_timing.sbatch

Results land in ./sd_timing_results/ with a .jsonl sidecar; re-submit with
--resume in the script if a task is requeued.
EOF
else
cat <<EOF

Next:
  scp $NAME.tar user@cluster:/scratch/you/
  ssh user@cluster
  tar -xf $NAME.tar && cd $NAME
  apptainer build mlrt.sif apptainer/mlrt.def
  # edit the paths at the top of the sbatch files, then:
  sbatch etc/slurm/benchmark_epoch_times.sbatch
  sbatch etc/slurm/inference_rerun.sbatch
EOF
fi
