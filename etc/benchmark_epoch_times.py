"""
Measure the per-epoch training cost of each architecture on one machine.

Why this exists: the training scripts never recorded a per-epoch time, and two
entries in paper 2's timing table look wrong (see REVIEW_NOTES.md section 7).
This re-measures all of them under identical conditions instead.

Method. Wall-clock time for a run of n epochs is

    t(n) = setup + n * per_epoch

so each configuration is run at several values of n and a straight line is
fitted. The slope is the per-epoch cost and the intercept is the fixed setup
cost -- interpreter start, CUDA context creation, loading the 2.8 GB data set,
cuDNN autotuning in the first epoch -- which therefore never contaminates the
result, with no warm-up handling or code instrumentation needed. The training
scripts are run unmodified, as subprocesses, so what is measured is the real
training loop and not a reimplementation of it.

Using three points rather than two also gives a contention check. On an idle
GPU t(n) is very nearly linear; if another job is competing, the points scatter.
The residual of the fit is reported as a percentage and anything above a few
per cent means the number should not be trusted. The original training runs
were spread over shared machines under unrecorded load, which is why the
times quoted in the papers were re-measured with this script.

Hyperparameters are read from each production run's own config, so the model,
batch size, learning rate and data set match the original runs exactly. Periodic
testing is pushed beyond the measured window; per-epoch validation is left on,
because it was on in the original runs and is part of the per-epoch cost.

IMPORTANT -- how to describe the result. This measures what each architecture
costs *today*, on *this* machine, with the *current* PyTorch and CUDA. It is not
a reconstruction of what the 2021 runs cost. Quote it as a like-for-like
comparison between architectures measured under identical conditions, which is
how the timing sections of both papers are now framed anyway. Do not present it
as the original wall-clock times.

Usage:
    python benchmark_epoch_times.py --data-dir /path/to/053_data_set
    python benchmark_epoch_times.py --data-dir ... --only MLP_MSE_H,CMLP_MSE_C
    python benchmark_epoch_times.py --data-dir ... --dry-run
"""

import argparse
import json
import os
import os.path as osp
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = osp.dirname(osp.abspath(__file__))
SRC = osp.join(HERE, '..', 'src')
PRODUCTION_RUNS = osp.join(HERE, '..', 'paper_data', 'production_runs')

# run directory -> training script that produced it
SCRIPT_FOR = {
    'MLP':   'mlp.py',
    'CVAE':  'cvae.py',
    'CGAN':  'cgan.py',
    'LSTM':  'lstm.py',
    'CMLP':  'cmlp.py',
    'CLSTM': 'clstm.py',
}

# the recurrent models cost minutes per epoch, so they get a shorter ladder
SLOW = ('LSTM', 'CLSTM')

# config keys that are booleans exposed as --flag / --no-flag pairs
BOOL_KEYS = ('batch_norm', 'dropout', 'filter_blowouts', 'filter_parameters', 'analysis')

# config keys that must never be forwarded
SKIP_KEYS = ('out_dir', 'data_dir', 'n_epochs', 'testing_interval', 'analysis',
             'early_stopping_threshold')


def read_log(run_dir):
    """The run's log is a flat 'key<TAB>value' file."""
    out = {}
    with open(osp.join(run_dir, 'log')) as f:
        for line in f:
            if '\t' in line:
                k, _, v = line.rstrip('\n').partition('\t')
                out[k.strip()] = v.strip()
    return out


def script_flags(script):
    """Ask the training script which options it accepts."""
    res = subprocess.run([sys.executable, script, '--help'],
                         cwd=SRC, capture_output=True, text=True)
    return set(re.findall(r'--([a-zA-Z0-9_\-]+)', res.stdout))


def build_command(script, cfg, data_dir, out_dir, n_epochs, accepted):
    """Turn a run's recorded config into a command line for its script."""
    cmd = [sys.executable, script,
           '--data_dir', data_dir,
           '--out_dir', out_dir,
           '--n_epochs', str(n_epochs),
           # push periodic testing beyond the measured window
           '--testing_interval', str(n_epochs + 10),
           '--no-analysis']

    for key, value in cfg.items():
        if key in SKIP_KEYS or key not in accepted:
            continue
        if key in BOOL_KEYS:
            cmd.append('--%s' % key if value == 'True' else '--no-%s' % key)
        else:
            cmd += ['--%s' % key, value]
    return cmd


def time_run(cmd, log_path):
    """Run once, return wall-clock seconds, or None if it failed."""
    with open(log_path, 'w') as log:
        start = time.time()
        rc = subprocess.call(cmd, cwd=SRC, stdout=log, stderr=subprocess.STDOUT)
        elapsed = time.time() - start
    return elapsed if rc == 0 else None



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

def fit_line(points):
    """
    Least-squares fit of t = setup + n * per_epoch.

    Returns (per_epoch, setup, residual_pct), where residual_pct is the largest
    deviation of a measured point from the fit, as a percentage of that point.
    Two points always fit exactly and report 0.
    """
    n = len(points)
    sx = sum(p[0] for p in points)
    sy = sum(p[1] for p in points)
    sxx = sum(p[0] * p[0] for p in points)
    sxy = sum(p[0] * p[1] for p in points)
    denom = n * sxx - sx * sx
    slope = (n * sxy - sx * sy) / denom
    intercept = (sy - slope * sx) / n
    worst = max(abs(t - (intercept + slope * x)) / t for x, t in points) * 100.0
    return slope, intercept, worst


def hms(seconds):
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return '%dh%02dm%02ds' % (h, m, s) if h else '%dm%02ds' % (m, s)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-dir', required=True, help='path to 053_data_set')
    ap.add_argument('--ladder', default='1,6,11',
                    help='epoch counts to time for the fast models (default: %(default)s)')
    ap.add_argument('--slow-ladder', default='1,3,5',
                    help='epoch counts for the LSTM / CLSTM models (default: %(default)s)')
    ap.add_argument('--only', default=None,
                    help='comma separated run names, e.g. MLP_MSE_H,CMLP_DTW_C')
    ap.add_argument('--out', default=osp.join(HERE, 'epoch_times.json'))
    ap.add_argument('--resume', action='store_true',
                    help='skip configurations already present in the .jsonl sidecar')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    if not args.dry_run and not osp.isdir(args.data_dir):
        sys.exit('data directory not found: %s' % args.data_dir)

    # Guard against being pointed at the wrong data set. The production runs all
    # used the 8-parameter 053 set; the 5-parameter 057 set otherwise fails deep
    # inside torch with an unhelpful shape mismatch.
    if not args.dry_run:
        import numpy as np
        pfile = osp.join(args.data_dir, 'data_parameters.npy')
        if not osp.isfile(pfile):
            sys.exit('%s does not look like a data set directory (no data_parameters.npy)' % args.data_dir)
        n_param = np.load(pfile).shape[1]
        if n_param != 8:
            sys.exit('data set at %s has %d parameters, but the production runs used 8.\n'
                     'Point --data-dir at 053_data_set.' % (args.data_dir, n_param))

    runs = sorted(d for d in os.listdir(PRODUCTION_RUNS) if d.startswith('production_'))
    if args.only:
        wanted = {w.strip() for w in args.only.split(',')}
        runs = [r for r in runs if r.replace('production_', '') in wanted]

    done = load_done(args.out, 'run')
    if done and not args.resume and not args.dry_run:
        sys.exit('%s already holds %d measurement(s).\n'
                 'Pass --resume to continue that run, or --out to write elsewhere.'
                 % (sidecar_path(args.out), len(done)))
    if done:
        print('resuming: %d configuration(s) already measured\n' % len(done))

    # Two directories, on purpose.
    #
    # The staging dir holds each training run's out_dir -- model checkpoints and
    # data products, tens of MB per run, thrown away afterwards. It goes under
    # $TMPDIR, which on a cluster should be node-local disk: those writes happen
    # inside the measured wall clock, so they must be fast and low variance.
    #
    # The logs are small text files that are the only way to diagnose a failed
    # configuration, so they go next to the results, on durable storage. Node
    # scratch is typically deleted the moment the job ends.
    work = tempfile.mkdtemp(prefix='ml-rt-bench-')
    log_dir = osp.splitext(osp.abspath(args.out))[0] + '_logs'
    os.makedirs(log_dir, exist_ok=True)
    print('staging (node-local, discarded): %s' % work)
    print('run logs (kept):                 %s\n' % log_dir)

    results = list(done.values())

    print('scratch directory: %s\n' % work)
    fast_ladder = [int(x) for x in args.ladder.split(',')]
    slow_ladder = [int(x) for x in args.slow_ladder.split(',')]

    header = '%-16s %-12s %9s %9s %9s %12s' % (
        'run', 'epochs', 's/epoch', 'setup s', 'residual', 'implied total')
    print(header); print('-' * len(header))

    for run in runs:
        name = run.replace('production_', '')
        arch = name.split('_')[0]
        script = SCRIPT_FOR.get(arch)
        if script is None:
            print('%-16s  no script known, skipped' % name)
            continue

        if name in done:
            r = done[name]
            print('%-16s %-12s %9.2f %9.1f %8.1f%% %12s   (from previous run)'
                  % (name, ','.join(str(n) for n in r['ladder']), r['per_epoch_s'],
                     r['setup_s'], r['residual_pct'], r['implied_total']))
            continue

        cfg = read_log(osp.join(PRODUCTION_RUNS, run))
        best_epoch = int(float(cfg.get('best_epoch', 0)))
        ladder = slow_ladder if arch in SLOW else fast_ladder

        if args.dry_run:
            print('%-16s %-12s (%s, best epoch %d)'
                  % (name, ','.join(str(n) for n in ladder), script, best_epoch))
            continue

        accepted = script_flags(script)
        points, failed = [], False
        for n in ladder:
            out_dir = osp.join(work, '%s_%d' % (name, n))
            cmd = build_command(script, cfg, osp.abspath(args.data_dir), out_dir, n, accepted)
            log_path = osp.join(log_dir, '%s_%d.log' % (name, n))
            t = time_run(cmd, log_path)
            if t is None:
                print('%-16s  FAILED at %d epochs' % (name, n))
                # Show the tail inline. Hunting through 54 log files to find out
                # that every configuration died the same way is no fun.
                try:
                    with open(log_path) as lf:
                        tail = [ln.rstrip() for ln in lf.readlines()[-12:]]
                    for ln in tail:
                        print('      | %s' % ln)
                except OSError:
                    pass
                print('      full log: %s' % log_path)
                failed = True
                break
            points.append((n, t))

        if failed:
            continue

        per_epoch, setup, resid = fit_line(points)
        total = per_epoch * best_epoch
        flag = '' if resid < 3.0 else '   <-- noisy, suspect contention'
        print('%-16s %-12s %9.2f %9.1f %8.1f%% %12s%s'
              % (name, ','.join(str(n) for n in ladder), per_epoch, setup, resid,
                 hms(total), flag))

        record = dict(run=name, script=script, ladder=ladder,
                      points=[(n, round(t, 2)) for n, t in points],
                      per_epoch_s=round(per_epoch, 2), setup_s=round(setup, 1),
                      residual_pct=round(resid, 2), best_epoch=best_epoch,
                      implied_total_s=round(total), implied_total=hms(total))
        append_result(args.out, record)
        results.append(record)

    if not args.dry_run:
        with open(args.out, 'w') as f:
            json.dump(results, f, indent=2)
        print('\nwrote %s' % args.out)
        print('run logs kept in %s' % log_dir)
        shutil.rmtree(work, ignore_errors=True)
    else:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == '__main__':
    main()
