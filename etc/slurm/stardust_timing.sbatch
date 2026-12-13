#!/usr/bin/env bash
#
# Re-time the STARDUST solver on a current CPU, on the same parameter
# distribution the emulator was trained on.
#
# Run the parallel pass FIRST. It is quick and it tells you what a profile
# actually costs, which is what you need to size --time for the serial pass.
#
#   MODE=parallel N_SAMPLES=128 sbatch -p <part> --exclusive --nodes=1 \
#       --ntasks=1 --cpus-per-task=<cores> --mem=0 --time=06:00:00 \
#       stardust_timing.sbatch
#
#   MODE=serial N_SAMPLES=40 sbatch -p <part> --exclusive --array=0-1 \
#       --ntasks=1 --cpus-per-task=1 --mem=0 --time=<see below> \
#       stardust_timing.sbatch
#
# --exclusive IS REQUIRED FOR THE SERIAL PASS. Without it the single-core tasks
# are packed onto shared nodes alongside other people's work, and the resulting
# per-profile times are contended -- which is exactly the defect that made the
# 2021 numbers unusable. One task per node, nothing else on it.
#
# The number of array tasks is therefore the number of NODES you are willing to
# occupy, not a throughput knob: keep it to 1 or 2. Each task runs one solver
# and leaves the node's other cores idle. That waste is the price of an
# uncontended measurement; keep N_SAMPLES small (20-40 total) to limit it.
#
# --array and --cpus-per-task cannot be set from inside this script: SLURM reads
# them before the shell runs. Set --time from the parallel pass as
#     (N_SAMPLES / number of array tasks) x median runtime x 1.5
# Raise --time instead if you prefer fewer, longer tasks.
#
# CPU-only; belongs on a CPU cluster, not the GPU one.
#
# ---------------------------------------------------------------------------
# Two passes, because they answer different questions. Run both.
#
# serial    One solver, one core, nothing competing. This is the honest
#           per-profile cost, and it is the number the papers' speed-up ratio
#           is built on -- "between 5 and 75 minutes per profile". Measured
#           under contention it would be meaningless, which is precisely how
#           the 2021 GPU timings went wrong.
#
#           A SLURM array of 10 tasks, one process each, so the tasks are
#           independent but no single measurement is contended.
#
# parallel  Many solvers at once on one node, which is how a catalogue would
#           actually be built and how STARDUST would be driven inside a 3-D
#           simulation. Reports profiles per hour. Per-run times come out
#           somewhat worse than the serial figure; that gap is the contention
#           cost and is worth quoting rather than hiding.
#
#           One exclusive node, --workers set to the core count.
# ---------------------------------------------------------------------------

#SBATCH --job-name=sd-timing
#SBATCH --mem=16G
# ^ fine for the serial pass (one solver, one core). NOT enough for a 64-worker
# parallel pass: each worker is a forked Python process that imports numpy and
# the sed package before spawning STARDUST, so budget a few hundred MB per
# worker. Override on the command line -- "--mem=0" requests all the memory on
# the node, which is the right thing to do when combined with --exclusive.
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=sd-timing-%A_%a.out
#SBATCH --error=sd-timing-%A_%a.err

# Every finished profile is appended to a .jsonl sidecar immediately and
# --resume skips what is already there, so a requeue costs at most the profile
# in flight -- worth having when individual runs can take an hour.

set -euo pipefail

# ----------------------------- edit these ----------------------------------
# BUNDLE defaults to the directory you ran sbatch from. SLURM exports
# SLURM_SUBMIT_DIR for exactly this, and sets the job's working directory to it,
# so submitting from the unpacked bundle root needs no editing at all. Falls back
# to $PWD when run outside SLURM. Override from the environment if you submit
# from somewhere else:
#     BUNDLE=/path/to/bundle sbatch etc/slurm/stardust_timing.sbatch
#
# Do NOT hardcode an absolute path here -- this file ships inside the bundle and
# is published with the paper, so a personal /users/<name>/... path would be
# wrong for every other reader.
BUNDLE=${BUNDLE:-${SLURM_SUBMIT_DIR:-$PWD}}

# STARDUST_REPO defaults to a checkout inside the bundle, which is where the
# setup instructions put it. Override if yours lives elsewhere:
#     STARDUST_REPO=$HOME/src/STARDUST sbatch ...
STARDUST_REPO=${STARDUST_REPO:-$BUNDLE/STARDUST}
SD_EXE=${SD_EXE:-$STARDUST_REPO/src/STARDUST}
PARAMS=${PARAMS:-$BUNDLE/paper_data/production_runs/production_MLP_MSE_H/data_products/best_parameters_H_1536_epochs.npy}
# Modules to load, space separated, or empty to load none. These MUST match what
# you built STARDUST with: a batch job does not inherit your interactive module
# list. Run 'module avail' to get the exact names on your site.
#   GCC    needed at runtime -- the binary wants the libstdc++ it was built
#          against, which is newer than many systems' default.
#   GSL    needed at runtime -- -lgsl and -lgslcblas are shared libraries.
#   Boost  build only; odeint is header-only, so nothing is linked. Harmless
#          to load, and listing it keeps this line a record of the build.
#   Python  numpy, scipy AND matplotlib are all needed: STARDUST's own
#           sed/sed.py imports matplotlib.pyplot at module level, so the import
#           fails without it even though nothing is plotted here. On EasyBuild
#           sites these usually come from SciPy-bundle plus a matplotlib module,
#           often built with foss-2022a -- which is GCC 11.3.0, so they match the
#           toolchain above. Check with:
#               module avail SciPy-bundle
#               module avail matplotlib
#           and add them below. A venv is only needed if no such modules exist.
#
# ORDER MATTERS HERE. Put any Anaconda/Python module FIRST and the compiler and
# GSL AFTER it. 'module load' prepends to LD_LIBRARY_PATH, so the last module
# loaded wins at runtime. Anaconda ships its own libstdc++ and, in some builds,
# its own libgsl; if it is loaded last, the STARDUST binary can resolve against
# those instead of the ones it was compiled against, giving either a wrong-GSL
# run or a "GLIBCXX_... not found" failure. Loading GCC and GSL afterwards puts
# their directories earlier in the search path. The ldd report below shows which
# libraries actually won, so check it rather than assuming.
MODULES=${MODULES:-"Anaconda3/2023.09-0 GCC/11.3.0 GSL/2.7 Boost/1.79.0"}

# If you must use a venv or conda instead of Python modules, set this to a
# command that activates it and leave the Python entries out of MODULES above:
#   PYENV=". $BUNDLE/venv/bin/activate"
#   PYENV="source ~/miniconda3/etc/profile.d/conda.sh && conda activate stardust"
PYENV=${PYENV:-}

# matplotlib is imported on a compute node with no display. Modern versions pick
# a headless backend automatically, but saying so costs nothing and removes one
# way for the import to fail.
export MPLBACKEND=${MPLBACKEND:-Agg}

# Give matplotlib a private, node-local config directory. The parallel pass forks
# up to 64 workers that each import matplotlib.pyplot, and if they share one
# MPLCONFIGDIR on a network home directory they race to build the font cache --
# which shows up as long stalls on the first wave, "Matplotlib is building the
# font cache" repeated dozens of times, or a corrupt cache warning. Building it
# once here, before any worker starts, means the forks inherit a warm cache.
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/mpl-$USER-${SLURM_JOB_ID:-interactive}}
mkdir -p "$MPLCONFIGDIR"

N_SAMPLES=${N_SAMPLES:-100}
# Overridable from the environment, like MODE. Two different considerations:
#   parallel  make this a MULTIPLE OF THE WORKER COUNT. With 64 workers and 100
#             samples the run is one full wave of 64 plus a ragged tail of 36,
#             during which 28 cores idle -- the reported throughput is then an
#             underestimate. 128 or 256 gives clean waves.
#   serial    fewer is fine. The point is the distribution of per-profile cost,
#             not a large sample, and every profile costs a full core-hour or
#             more. 20-40 characterises the range.
OUTDIR=$PWD/sd_timing_results

# WORKDIR is where the solver actually runs. It MUST be node-local for the
# parallel pass.
#
# An earlier version of this file put it on the shared filesystem, reasoning that
# STARDUST's output is small and the cost is dominated by the ODE solve. That was
# wrong, and a 64-worker run demonstrated it: every process regenerates its own
# ion/temperature/Compton tables before integrating, and 64 concurrent table
# builds against a network filesystem starve each other. The symptom is a job
# that produces no completed profiles at all, run logs that stop after the
# parameter block with differing numbers of table_*.dat written, and a node on
# which only two or three solvers are on CPU while the rest block on I/O.
#
# The profiles are discarded after timing anyway, so nothing here needs to
# survive the job -- only $OUTDIR/*.json{,l}, which stay on the shared
# filesystem so --resume works across a requeue.
#
# Override WORKDIR if your site's node-local disk is somewhere other than /tmp
# (check with 'df -h /tmp /scratch /local'). Set it to a path under $OUTDIR only
# if you have a single worker and want to inspect the output.
WORKDIR=${WORKDIR:-/tmp/sd-work-$USER-${SLURM_JOB_ID:-interactive}}

# Stagger between worker launches, in seconds. Leave empty to let the value be
# derived from the worker count below; set it to override.
#
# Why it matters: each solver spends its first several minutes building ion,
# temperature and Compton tables, which is I/O bound. If all workers do that at
# once they starve each other -- a 64-worker run on a shared filesystem produced
# no completed profiles at all. The script's own default of 2 x workers is far
# too small; make_sd_catalog.py used one to three MINUTES between launches.
#
# The derived default below spreads launches over roughly 50 s x workers, so that
# only a handful of solvers are in the table phase simultaneously. Note this
# delays each run's START only: the sleep happens before the clock starts, so
# measured runtimes are unaffected and a generous value costs wall-clock, not
# accuracy. It is set to ZERO for a single worker, where there is nothing to
# stagger and it would otherwise add ~25 min of pure sleep per profile.
STAGGER=${STAGGER:-}

# Number of concurrent solvers. Empty means "use the mode default": 1 for serial,
# $SLURM_CPUS_PER_TASK for parallel. Set it explicitly to measure a point on the
# scaling curve, e.g. WORKERS=4 or WORKERS=16 with MODE=parallel. The output
# filename records the value, so several jobs can share one $OUTDIR.
WORKERS=${WORKERS:-}
MODE=${MODE:-serial}
# ---------------------------------------------------------------------------
#
# Submit with the matching resource request:
#   MODE=serial   sbatch --array=0-9 --ntasks=1 --cpus-per-task=1  stardust_timing.sbatch
#   MODE=parallel sbatch --exclusive --ntasks=1 --cpus-per-task=32 stardust_timing.sbatch

mkdir -p "$OUTDIR"

# Create the node-local work directory, and remove ONLY a directory we made
# ourselves under the expected prefix. The case guard matters: an earlier
# version of the GPU benchmark trapped on $TMPDIR and would have rm -rf'd /tmp.
OWNED_WORKDIR=""
if mkdir -p "$WORKDIR" 2>/dev/null; then
    OWNED_WORKDIR="$WORKDIR"
else
    echo "!! could not create WORKDIR=$WORKDIR"; exit 1
fi
cleanup_workdir () {
    case "${OWNED_WORKDIR:-}" in
        /tmp/sd-work-*|/scratch/*/*|/local/*/*) rm -rf -- "$OWNED_WORKDIR" ;;
        *) : ;;
    esac
}
trap cleanup_workdir EXIT INT TERM
echo "bundle : $BUNDLE"
echo "stardust: $STARDUST_REPO"
for path in "$SD_EXE" "$PARAMS" "$STARDUST_REPO/scripts/sed_generator"; do
    [ -e "$path" ] || { echo "!! not found: $path"
        echo "   BUNDLE resolved to $BUNDLE -- submit from the bundle root, or"
        echo "   set BUNDLE / STARDUST_REPO in the environment."; exit 1; }
done
echo "workdir: $WORKDIR  (node-local, discarded)"
df -h "$WORKDIR" | tail -1 | sed 's/^/    /'
NCPU=${SLURM_CPUS_PER_TASK:-1}

echo "=============================================================="
echo "mode   : $MODE"
echo "job    : ${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-?}} task ${SLURM_ARRAY_TASK_ID:-0}"
echo "node   : $(hostname)"
echo "cpu    : $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | xargs)"
echo "cores  : $NCPU"
echo "date   : $(date -Is)"
echo "=============================================================="

# ---------------------------------------------------------------------------
# Environment. A batch job does NOT inherit your interactive module list, so
# whatever you loaded to BUILD STARDUST must be loaded again here or the binary
# dies at startup with e.g.
#     error while loading shared libraries: libconfig.so.11
# Driven by the MODULES variable set above; edit it there, not here.
#
# STARDUST links -lconfig, and libconfig is often NOT available as a module. If
# you built it by hand into ~/local (docs/SETUP.md scenario C), the linker found
# it via the Makefile's CONF_LIB, but the RUNTIME loader still needs telling:
# export LD_LIBRARY_PATH="$HOME/local/lib:${LD_LIBRARY_PATH:-}"
#
# Version notes, since the modules on some sites lag the STARDUST docs:
#   GSL    any 2.x is fine. rt.c uses the old gsl_odeiv interface, deprecated
#          since GSL 1.15 but still shipped; there is no lower bound in practice.
#   Boost  only numeric/odeint.hpp and phoenix/{core,operator}.hpp are used,
#          present since 1.53 and 1.47 respectively. 1.79 is fine -- and note the
#          `check` macro clash recorded in docs/ROADMAP.md was introduced by
#          Boost 1.91, so an older module avoids it rather than causing it.
#   GCC    11.3 is fine. Note that STARDUST's Makefile defined CPPSTD
#          (-std=gnu++17) but never passed it to the compiler, so the standard
#          came from g++'s default: gnu++17 on GCC 11+, gnu++14 on GCC 10 and
#          earlier. Fixed by adding $(CPPSTD) to CFLAGS -- a no-op on GCC 11+,
#          but it makes the build deterministic across toolchains. If you build
#          with an older GCC, make sure you have that fix.
#
# The sed generator needs numpy and scipy. A venv or the STARDUST conda env both
# satisfy that:
# source ~/miniconda3/etc/profile.d/conda.sh && conda activate stardust
# . "$BUNDLE/venv/bin/activate"
# ---------------------------------------------------------------------------

if [ -n "${MODULES:-}" ]; then
    if command -v module >/dev/null 2>&1; then
        echo "==> module load $MODULES"
        # shellcheck disable=SC1091
        module purge  >/dev/null 2>&1 || true
        # Deliberately unquoted: MODULES is a space-separated list.
        # shellcheck disable=SC2086
        module load $MODULES || { echo "!! module load failed"; exit 1; }
        module list 2>&1 | sed 's/^/    /'
    else
        echo "!! MODULES is set but no 'module' command is available."
        echo "   Set MODULES= (empty) if this site does not use Lmod."
        exit 1
    fi
fi

if [ -n "${PYENV:-}" ]; then
    echo "==> $PYENV"
    eval "$PYENV" || { echo "!! could not activate the Python environment"; exit 1; }
fi

# Check the Python side before queueing 128 profiles. matplotlib is the one that
# surprises people: it is imported by sed/sed.py at module level.
python - <<'PYCHECK' || { echo "!! Python dependencies incomplete -- see above"; exit 1; }
import sys
missing = []
for mod in ('numpy', 'scipy', 'scipy.integrate', 'matplotlib', 'matplotlib.pyplot'):
    try:
        __import__(mod)
    except Exception as e:
        missing.append('%s (%s)' % (mod, e))
if missing:
    print('missing Python modules:')
    for m in missing:
        print('   ' + m)
    print('STARDUST\'s sed/sed.py imports all of these at module level.')
    print('Add SciPy-bundle and matplotlib to MODULES, or set PYENV.')
    sys.exit(1)
import numpy, scipy, matplotlib
# Touch a figure so the font cache is built now, in this single process, rather
# than concurrently by every forked worker later.
import matplotlib.pyplot as plt
fig = plt.figure(); plt.close(fig)
print('python  %s' % sys.version.split()[0])
print('numpy %s | scipy %s | matplotlib %s'
      % (numpy.__version__, scipy.__version__, matplotlib.__version__))
print('MPLCONFIGDIR %s' % matplotlib.get_configdir())
PYCHECK

# Fail early and clearly if the binary cannot start, rather than after the first
# profile has already been queued.
if ! "$SD_EXE" --help >/dev/null 2>&1 && ! [ -x "$SD_EXE" ]; then
    echo "!! $SD_EXE is missing or not executable."
    echo "   Build it first: cd \$STARDUST_REPO/src && make"
    exit 1
fi
if ldd "$SD_EXE" 2>/dev/null | grep -q 'not found'; then
    echo "!! $SD_EXE has unresolved shared libraries:"
    ldd "$SD_EXE" | grep 'not found' | sed 's/^/     /'
    echo "   Load the same modules you built with, and add any hand-built"
    echo "   prefixes to LD_LIBRARY_PATH. See the notes above."
    exit 1
fi

# Report WHICH libgsl and libstdc++ won. A run that resolves against Anaconda's
# copies instead of the module's is not obviously broken -- it just silently uses
# a different GSL than it was compiled against -- so record it in the log.
echo "==> resolved libraries"
ldd "$SD_EXE" 2>/dev/null | grep -E 'libgsl|libgslcblas|libstdc\+\+|libconfig' \
    | sed 's/^/    /' || true
case "$(ldd "$SD_EXE" 2>/dev/null | grep -m1 libgsl)" in
    *conda*|*anaconda*)
        echo "    !! WARNING: libgsl resolved inside an Anaconda tree, not the GSL"
        echo "       module. Load Anaconda BEFORE GCC/GSL in MODULES." ;;
esac

COMMON=(
    --sd-exe      "$SD_EXE"
    --sed-package "$STARDUST_REPO/scripts/sed_generator"
    --parameters  "$PARAMS"
    --n           "$N_SAMPLES"
)

if [ "$MODE" = "serial" ]; then
    TASK=${SLURM_ARRAY_TASK_ID:-0}
    NW=${WORKERS:-1}
    SG=${STAGGER:-$(( NW == 1 ? 0 : 50 * NW ))}
    echo "workers: $NW   stagger: ${SG}s"
    python "$BUNDLE/etc/stardust_timing/run_stardust_timing.py" "${COMMON[@]}" \
        --workers  "$NW" \
        --shard    "$TASK" \
        --n-shards "${SLURM_ARRAY_TASK_COUNT:-1}" \
        --resume \
        --work-dir "$WORKDIR/serial_$TASK" \
        --stagger  "$SG" \
        --out      "$OUTDIR/serial_${NW}workers_shard$TASK.json"
else
    NW=${WORKERS:-$NCPU}
    SG=${STAGGER:-$(( NW == 1 ? 0 : 50 * NW ))}
    echo "workers: $NW   stagger: ${SG}s"
    python "$BUNDLE/etc/stardust_timing/run_stardust_timing.py" "${COMMON[@]}" \
        --workers  "$NW" \
        --resume \
        --work-dir "$WORKDIR/parallel" \
        --stagger  "$SG" \
        --out      "$OUTDIR/parallel_${NW}workers.json"
fi

echo
echo "finished: $(date -Is)"
echo
echo "Merge the serial shards with:"
cat <<'MERGE'
  python - <<'PY'
  import json, glob
  runs = []
  for f in glob.glob('sd_timing_results/serial_*.json'):
      runs += json.load(open(f))['runs']
  t = sorted(r['runtime_s'] for r in runs if r['returncode'] == 0)
  print('%d profiles   min %.1f min   median %.1f min   max %.1f min'
        % (len(t), t[0]/60, t[len(t)//2]/60, t[-1]/60))
  print('peak memory of a single solver: %.0f MB'
        % max(r['peak_rss_mb'] for r in runs))
  PY
MERGE
