"""
Time N STARDUST runs drawn from the ML-RT parameter distribution.

Why this exists: both papers quote "between 5 and 75 minutes" per profile as the
cost of the radiative transfer solver, and every speed-up figure is measured
against it. That number is from 2021 CPUs. If the emulator side is re-timed on
current hardware (see etc/benchmark_epoch_times.py) the solver side has to be
re-timed too, otherwise the ratio is inflated by a hardware generation.

What it does, per sample:
  1. takes an 8-parameter vector from the ML-RT test set, so the timing
     distribution matches the problems the emulator was actually trained on,
  2. generates the corresponding SED with STARDUST's own sed package, using the
     same mapping as scripts/sed_generator/comparison_runs_ml-rt.py,
  3. writes a config from SD_CONFIG_TEMPLATE,
  4. runs the STARDUST binary and records the wall-clock time.

Parameter order in the ML-RT vectors (see src/common/settings_parameters.py):
  0 log10 M_halo   1 redshift        2 source age [Myr]   3 -alpha_QSO
  4 eps_QSO        5 f_esc           6 alpha_IMF          7 log10 M_min,*

Two measurements, and they answer different questions -- run both.

  --workers 1   the cost of ONE profile with nothing competing for the core.
                This is the number the papers' speed-up ratio is built on, and
                it is only meaningful uncontended.

  --workers N   throughput with N solvers running at once, which is how a
                catalogue would actually be built and how STARDUST would be
                driven inside a 3-D simulation. Reports runs per hour as well
                as per-run times. Per-run times will be somewhat worse than the
                serial figure -- that difference is the contention, and it is
                worth quoting rather than hiding.

Each run gets its own subdirectory, so nothing collides and the memory high
water mark of a single solver is reported (useful for choosing N).

Usage:
    python run_stardust_timing.py --sd-exe /path/to/STARDUST \\
        --sed-package /path/to/STARDUST/scripts/sed_generator \\
        --parameters best_parameters_H_1536_epochs.npy \\
        --n 100 --workers 1 --out serial.json

    python run_stardust_timing.py ... --n 100 --workers 32 --out parallel.json

    # one shard of an array job
    python run_stardust_timing.py ... --shard 3 --n-shards 10
"""

import argparse
import functools
import glob
import json
import multiprocessing
import os
import os.path as osp
import random
import resource
import shutil
import subprocess
import sys
import time

HERE = osp.dirname(osp.abspath(__file__))

# defaults matching the ML-RT data set generation
N_GRID = 1000
STAR_MASS_MAX = 500
IMF_BINS = 50


def load_parameters(path, n, seed, shard, n_shards):
    import numpy as np
    p = np.load(path)
    if p.ndim != 2 or p.shape[1] != 8:
        sys.exit('expected an (N, 8) parameter array, got %s' % (p.shape,))
    rng = np.random.default_rng(seed)
    idx = rng.choice(p.shape[0], size=min(n, p.shape[0]), replace=False)
    idx.sort()
    if n_shards > 1:
        idx = idx[shard::n_shards]
    return [(int(i), p[i]) for i in idx]


def write_config(template, out_path, sed_name, log_mhalo, redshift, source_age):
    """Fill the SD_CONFIG_TEMPLATE placeholders for one run."""
    with open(template) as f:
        text = f.read()
    text = (text.replace('P.pathSED', sed_name)
                .replace('P.haloMass', '%f' % log_mhalo)
                .replace('P.zLow', '%f' % redshift)
                .replace('P.zHigh', '%f' % redshift))
    # the template hard-codes a 10 Myr lifetime; use the sampled age instead
    out = []
    for line in text.split('\n'):
        if 'sourceLifetime' in line:
            line = '    sourceLifetime      = %.6f;' % source_age
        out.append(line)
    with open(out_path, 'w') as f:
        f.write('\n'.join(out))



# -----------------------------------------------------------------
#  Crash / eviction safety
#
#  Results are appended to a .jsonl sidecar as each measurement finishes, so
#  an evicted job loses at most the item in flight. --resume picks up where a
#  previous invocation stopped. Without --resume an existing sidecar is left
#  alone and the script refuses to run, rather than silently discarding it.
# -----------------------------------------------------------------
def sidecar_path(out_path):
    return osp.splitext(out_path)[0] + '.jsonl'


def load_done(out_path, key):
    """Return {key_value: record} for everything already measured."""
    path = sidecar_path(out_path)
    done = {}
    if osp.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue          # truncated final line from a hard kill
                done[rec[key]] = rec
    return done


def append_result(out_path, record):
    with open(sidecar_path(out_path), 'a') as f:
        f.write(json.dumps(record) + '\n')
        f.flush()
        os.fsync(f.fileno())

def run_one(job, work, template, sed_package, keep_profiles, stagger):
    """
    Generate the SED, write the config, run STARDUST, return the timing.

    Runs in its own subdirectory so that concurrent solvers cannot collide over
    config or output file names.
    """
    index, p = job
    sys.path.insert(0, osp.abspath(sed_package))
    from sed import sed

    log_mhalo, redshift, age = float(p[0]), float(p[1]), float(p[2])
    qso_alpha, qso_eff = float(p[3]), float(p[4])
    f_esc, imf_index, log_mmin = float(p[5]), float(p[6]), float(p[7])

    # A previous, interrupted attempt may have left this directory behind with
    # a half-written SED or output profile in it. Start clean.
    run_dir = osp.join(work, 'idx%05d' % index)
    shutil.rmtree(run_dir, ignore_errors=True)
    os.makedirs(run_dir)
    os.symlink(osp.join(work, 'STARDUST'), osp.join(run_dir, 'STARDUST'))

    sed_name, cfg_name = 'sed.dat', 'config.dat'
    sed.generate_SED_IMF_PL(haloMass=10 ** log_mhalo, redshift=redshift,
                            eLow=10.4, eHigh=1.e4, N=N_GRID, logGrid=True,
                            starMassMin=10 ** log_mmin, starMassMax=STAR_MASS_MAX,
                            imfBins=IMF_BINS, imfIndex=imf_index, fEsc=f_esc,
                            alpha=qso_alpha, qsoEfficiency=qso_eff,
                            targetSourceAge=age,
                            fileName=osp.join(run_dir, sed_name))
    write_config(template, osp.join(run_dir, cfg_name), sed_name,
                 log_mhalo, redshift, age)

    # STARDUST is I/O heavy while it builds its tables, so launching many at
    # once hammers the filesystem. make_sd_catalog.py staggers starts for the
    # same reason.
    if stagger:
        time.sleep(random.uniform(0, stagger))

    before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    start = time.time()
    rc = subprocess.call(['./STARDUST', cfg_name], cwd=run_dir,
                         stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    elapsed = time.time() - start
    after = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    # ru_maxrss is KB on Linux and BYTES on macOS, so the divisor differs. An
    # earlier version applied a 1024 scale factor and then divided by 1048576 in
    # both cases, which under-reported by 1024x on Linux -- a solver peaking at
    # 1.8 GB was logged as "1.8 MB". Worth getting right: it is what sizes
    # --mem for the parallel pass, where 64 workers at 1.8 GB need ~115 GB.
    divisor = 1048576.0 if sys.platform == 'darwin' else 1024.0
    peak_mb = max(after - before, after) / divisor

    # Measure the ion/temperature/Compton tables before removing them. Each run
    # regenerates its own set, they are the I/O-heavy part of the solve, and they
    # dominate the disk footprint: a 64-worker run left 44 GB behind when it was
    # killed mid-flight. Recording the size is also useful in its own right --
    # it quantifies the per-profile I/O volume, which is what limits catalogue
    # generation on a shared filesystem.
    tables = glob.glob(osp.join(run_dir, 'table_*.dat'))
    tables_mb = sum(os.path.getsize(t) for t in tables) / 1048576.0 if tables else 0.0

    if keep_profiles:
        # Keep the profiles, the SED, the config and the log, but never the
        # tables: they are regenerable, are not results, and a handful of runs
        # is enough to exhaust a disk quota.
        for t in tables:
            try:
                os.remove(t)
            except OSError:
                pass
    else:
        shutil.rmtree(run_dir, ignore_errors=True)

    return dict(index=index, parameters=[float(x) for x in p],
                tables_mb=round(tables_mb, 1), n_tables=len(tables),
                log_mhalo=log_mhalo, redshift=redshift, source_age_myr=age,
                f_esc=f_esc, runtime_s=round(elapsed, 2),
                peak_rss_mb=round(peak_mb, 1), returncode=rc)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sd-exe', required=True, help='path to the STARDUST binary')
    ap.add_argument('--sed-package', required=True,
                    help='path to STARDUST/scripts/sed_generator (contains the sed package)')
    ap.add_argument('--template', default=None,
                    help='SD_CONFIG_TEMPLATE (default: alongside the sed package)')
    ap.add_argument('--parameters', required=True,
                    help='.npy of shape (N, 8), e.g. a best_parameters_* file from a production run')
    ap.add_argument('--n', type=int, default=100, help='how many to sample (default: %(default)s)')
    ap.add_argument('--seed', type=int, default=42, help='sampling seed (default: %(default)s)')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--n-shards', type=int, default=1)
    ap.add_argument('--workers', type=int, default=1,
                    help='concurrent STARDUST processes. 1 (default) measures the '
                         'uncontended per-profile cost; N measures catalogue throughput')
    ap.add_argument('--stagger', type=float, default=None,
                    help='seconds to randomly delay each launch, to spread the I/O '
                         'burst at start-up (default: 0 for --workers 1, else 2*workers)')
    ap.add_argument('--work-dir', default=None, help='where to run (default: a temp dir)')
    ap.add_argument('--keep-profiles', action='store_true',
                    help='keep the output profiles instead of deleting them after timing')
    ap.add_argument('--out', default='stardust_timing.json')
    ap.add_argument('--resume', action='store_true',
                    help='skip samples already present in the .jsonl sidecar')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    sys.path.insert(0, osp.abspath(args.sed_package))
    template = args.template or osp.join(args.sed_package, '..', 'catalog', 'SD_CONFIG_TEMPLATE')
    if not args.dry_run:
        from sed import sed  # noqa: E402
        if not osp.isfile(args.sd_exe):
            sys.exit('STARDUST binary not found: %s' % args.sd_exe)
        if not osp.isfile(template):
            sys.exit('config template not found: %s' % template)

    samples = load_parameters(args.parameters, args.n, args.seed, args.shard, args.n_shards)
    print('%d samples in this shard (%d of %d)' % (len(samples), args.shard, args.n_shards))

    done = load_done(args.out, 'index')
    if done and not args.resume and not args.dry_run:
        sys.exit('%s already holds %d result(s).\n'
                 'Pass --resume to continue that run, or --out to write elsewhere.'
                 % (sidecar_path(args.out), len(done)))
    if done:
        samples = [(i, p) for i, p in samples if i not in done]
        print('resuming: %d already done, %d left' % (len(done), len(samples)))
    print()

    work = args.work_dir or osp.join(os.getcwd(), 'sd_timing_shard%02d' % args.shard)
    os.makedirs(work, exist_ok=True)
    sd_local = osp.join(work, 'STARDUST')
    if not args.dry_run and not osp.exists(sd_local):
        shutil.copy(args.sd_exe, sd_local)
        os.chmod(sd_local, 0o755)

    stagger = args.stagger if args.stagger is not None else (0 if args.workers == 1 else 2.0 * args.workers)

    print('workers: %d%s' % (args.workers,
                             '   (uncontended per-profile cost)' if args.workers == 1
                             else '   (throughput; per-run times include contention)'))
    if stagger:
        print('stagger: up to %.0f s per launch' % stagger)
    print()

    header = '%6s %9s %7s %7s %9s %10s %9s %9s' % (
        'idx', 'logMhalo', 'z', 't[Myr]', 'f_esc', 'runtime', 'peak MB', 'tbl MB')
    print(header); print('-' * len(header))

    if args.dry_run:
        for index, p in samples:
            print('%6d %9.3f %7.3f %7.2f %9.3f %10s %9s %9s'
                  % (index, float(p[0]), float(p[1]), float(p[2]), float(p[5]),
                     '-', '-', '-'))
        return

    task = functools.partial(run_one, work=work, template=osp.abspath(template),
                             sed_package=args.sed_package,
                             keep_profiles=args.keep_profiles, stagger=stagger)

    wall_start = time.time()
    results = list(done.values())
    if args.workers == 1:
        for job in samples:
            r = task(job)
            append_result(args.out, r)
            results.append(r)
            print('%6d %9.3f %7.3f %7.2f %9.3f %9.1fs %9.1f%s'
                  % (r['index'], r['log_mhalo'], r['redshift'], r['source_age_myr'],
                     r['f_esc'], r['runtime_s'], r['peak_rss_mb'],
                     '' if r['returncode'] == 0 else '  FAILED rc=%d' % r['returncode']))
    else:
        with multiprocessing.Pool(args.workers) as pool:
            for r in pool.imap_unordered(task, samples):
                append_result(args.out, r)
                results.append(r)
                print('%6d %9.3f %7.3f %7.2f %9.3f %9.1fs %9.1f %9.1f%s'
                      % (r['index'], r['log_mhalo'], r['redshift'], r['source_age_myr'],
                         r['f_esc'], r['runtime_s'], r['peak_rss_mb'],
                         r.get('tables_mb', 0.0),
                         '' if r['returncode'] == 0 else '  FAILED rc=%d' % r['returncode']))
    wall = time.time() - wall_start

    if args.dry_run:
        return

    payload = dict(workers=args.workers, wall_clock_s=round(wall, 1),
                   n_samples=len(samples), runs=results)
    with open(args.out, 'w') as f:
        json.dump(payload, f, indent=2)

    ok = sorted(r['runtime_s'] for r in results if r['returncode'] == 0)
    bad = [r for r in results if r['returncode'] != 0]
    if ok:
        print('\n%d successful runs, %d failed' % (len(ok), len(bad)))
        print('   per profile   min %.1f min   median %.1f min   max %.1f min'
              % (ok[0] / 60, ok[len(ok) // 2] / 60, ok[-1] / 60))
        mem = max(r['peak_rss_mb'] for r in results)
        print('   peak memory of a single solver: %.0f MB' % mem)
        tot_tbl = sum(r.get('tables_mb', 0.0) for r in results)
        if tot_tbl:
            print('   tables written and deleted: %.1f GB total, %.0f MB per profile'
                  % (tot_tbl / 1024.0, tot_tbl / max(len(results), 1)))
        print('   shard wall clock: %s' % hms(wall))
        print('   throughput: %.1f profiles per hour with %d worker(s)'
              % (3600.0 * len(ok) / wall, args.workers))
        if args.workers > 1:
            print('\n   Compare the per-profile median against a --workers 1 run: the'
                  '\n   difference is the contention cost, and the throughput figure is'
                  '\n   the one that matters for building a catalogue.')
    print('\nwrote %s' % args.out)


if __name__ == '__main__':
    main()
