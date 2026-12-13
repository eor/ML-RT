"""
Inference throughput as a function of batch size.

Why not just quote the batch-of-one number. At batch size 1 these models are far
too small to occupy a GPU: what is measured is kernel-launch overhead, the
Python dispatch path and the CUDA API, none of which improve with a faster card.
That figure is a *latency*, it is close to a worst case, and it says as much
about the PyTorch version as about the network. The published 2021 numbers were
taken with a much thinner PyTorch and are correspondingly faster.

What a computational astrophysicist actually wants to know is different:

  1. How long does it take to build a catalogue of N sources?
  2. Could this be embedded in a large 3-D simulation, generating profiles for
     every halo in a snapshot, instead of solving 1-D RT over and over?

Both are throughput questions at large batch, not latency questions at batch 1.
This script sweeps the batch size and reports, for each architecture:

  - time per profile, which falls steeply once the launch overhead is amortised
  - profiles per second, and where that saturates
  - peak GPU memory, so you can tell whether your N halos fit in one batch

THE UNIT MATTERS. One STARDUST run yields all four tracked quantities
(x_HII, x_HeII, x_HeIII, T). The coupled models do the same in one forward pass,
so they compare directly. The single-profile architectures yield one quantity
per pass, and only H and T models were ever trained -- there is no He_II or
He_III model -- so they cannot replace the solver for this purpose at any speed.
Numbers are therefore reported per profile AND, for the coupled models, per
complete profile set.

Usage:
    python inference_batch_sweep.py --models CMLP,CLSTM,MLP \\
        --pretrained ../paper_data/pretrained_models \\
        --batches 1,8,64,512,4096,32768 --out batch_sweep.json
"""

import argparse
import json
import os.path as osp
import sys
import time

sys.path.append(osp.join(osp.dirname(osp.abspath(__file__)), '..', 'src'))

import numpy as np                                            # noqa: E402
import torch                                                  # noqa: E402

from common.utils import utils_load_config, utils_scale_parameters   # noqa: E402
from common.settings import SCALE_PARAMETERS                  # noqa: E402
import common.settings_parameters as sp                       # noqa: E402
from models.mlp import MLP1                                   # noqa: E402
from models.cvae import CVAE1                                 # noqa: E402
from models.cgan import Generator1, Generator2                # noqa: E402
from models.lstm import LSTM1                                 # noqa: E402
from models.cmlp import CMLP                                  # noqa: E402
from models.clstm import CLSTM                                # noqa: E402


# how many of the four tracked quantities one forward pass yields
PROFILES_PER_PASS = {'MLP': 1, 'CVAE': 1, 'CGAN': 1, 'LSTM': 1, 'CMLP': 4, 'CLSTM': 4}

# a representative parameter vector; the timing does not depend on its values
REFERENCE_PARAMETERS = [10.0, 9.0, 10.0, 1.0, 0.1, 0.1, 2.35, 2.0]


def build(model_name, pretrained_dir, device):
    """Load a pretrained model and return (callable, description)."""
    def cfg_of(tag):
        import io, contextlib
        with contextlib.redirect_stdout(io.StringIO()):
            return utils_load_config(pretrained_dir, file_name='config_%s.dict' % tag)

    if model_name == 'MLP':
        c = cfg_of('H_MLP'); m = MLP1(c)
        state = 'best_model_H_MLP.pth.tar'
    elif model_name == 'CVAE':
        c = cfg_of('H_CVAE'); m = CVAE1(c)
        state = 'best_model_H_CVAE.pth.tar'
    elif model_name == 'CGAN':
        c = cfg_of('H_CGAN')
        m = Generator2(c) if getattr(c, 'gen_model', 'GEN1') == 'GEN2' else Generator1(c)
        state = 'best_model_H_CGAN.pth.tar'
    elif model_name == 'LSTM':
        c = cfg_of('H_LSTM'); m = LSTM1(c, device)
        state = 'best_model_H_LSTM.pth.tar'
    elif model_name == 'CMLP':
        c = cfg_of('C_CMLP'); m = CMLP(c, device)
        state = 'best_model_C_CMLP.pth.tar'
    elif model_name == 'CLSTM':
        c = cfg_of('C_CLSTM'); m = CLSTM(c, device)
        state = 'best_model_C_CLSTM.pth.tar'
    else:
        raise ValueError('unknown model %s' % model_name)

    m.load_state_dict(torch.load(osp.join(pretrained_dir, state), map_location=device))
    m.to(device).eval()
    return m, c


def make_inputs(model_name, config, batch, device):
    """Build the tensors one forward pass needs, for the given batch size."""
    p = np.tile(np.array(REFERENCE_PARAMETERS, dtype=np.float32), (batch, 1))
    if SCALE_PARAMETERS:
        p = utils_scale_parameters(limits=sp.p8_limits, parameters=p)
    params = torch.from_numpy(p).float().to(device)

    if model_name == 'CVAE':
        latent = torch.zeros((batch, config.latent_dim), device=device)
        return lambda: model_call_cvae(latent, params)
    if model_name == 'CGAN':
        # latent_dim is 0 for the trained CGANs: the generator is conditioned
        # purely on the parameter vector and draws no noise, so the first layer
        # is latent_dim + n_parameters = 8 wide. Do NOT coerce 0 to 1 -- a
        # 1-wide noise vector makes the input 9 wide and the forward pass dies
        # with "mat1 and mat2 shapes cannot be multiplied (1x9 and 8x128)".
        # torch.cat handles the zero-width tensor without complaint.
        latent = torch.zeros((batch, int(getattr(config, 'latent_dim', 0))), device=device)
        return lambda: (latent, params)
    return lambda: (params,)


def model_call_cvae(latent, params):
    return (torch.cat((latent, params), 1),)


def time_batch(model, model_name, call_args, warmup_s, min_iters, max_iters):
    """
    Time one forward pass. Warms up for a fixed duration so the card reaches a
    stable clock state, then averages over CUDA events.
    """
    fn = model.decode if model_name == 'CVAE' else model
    args = call_args()

    with torch.no_grad():
        t0 = time.time()
        n = 0
        while n < min_iters or time.time() - t0 < warmup_s:
            fn(*args)
            n += 1
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        # scale the iteration count to the cost of one call
        per_call = (time.time() - t0) / max(n, 1)
        iters = int(min(max_iters, max(min_iters, 1.0 / max(per_call, 1e-6))))

        if torch.cuda.is_available():
            starter = torch.cuda.Event(enable_timing=True)
            ender = torch.cuda.Event(enable_timing=True)
            samples = np.zeros(iters)
            for i in range(iters):
                starter.record()
                fn(*args)
                ender.record()
                torch.cuda.synchronize()
                samples[i] = starter.elapsed_time(ender)
        else:
            samples = np.zeros(iters)
            for i in range(iters):
                s = time.perf_counter()
                fn(*args)
                samples[i] = (time.perf_counter() - s) * 1000.0

    return float(samples.mean()), float(samples.std()), iters


def gpu_clock():
    try:
        import subprocess
        return subprocess.run(
            ['nvidia-smi', '--query-gpu=clocks.sm,clocks.max.sm,power.draw',
             '--format=csv,noheader'], capture_output=True, text=True,
            timeout=5).stdout.strip().split('\n')[0]
    except Exception:
        return 'n/a'


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pretrained', default=osp.join(osp.dirname(osp.abspath(__file__)),
                                                     '..', 'paper_data', 'pretrained_models'))
    ap.add_argument('--models', default='MLP,CVAE,CGAN,LSTM,CMLP,CLSTM')
    ap.add_argument('--batches', default='1,8,64,512,4096,32768')
    ap.add_argument('--warmup-seconds', type=float, default=2.0)
    ap.add_argument('--min-iters', type=int, default=20)
    ap.add_argument('--max-iters', type=int, default=1000)
    ap.add_argument('--out', default='batch_sweep.json')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('device: %s' % device)
    if device.type == 'cuda':
        print('gpu   : %s' % torch.cuda.get_device_name(0))
        print('clocks: %s  (idle, before load)' % gpu_clock())
    print()

    batches = [int(b) for b in args.batches.split(',')]
    results = []
    failures = []

    def save():
        """
        Write the results file after every batch point. The sweep is long and
        runs last in the job, so a crash or a wall-clock timeout at the far end
        used to discard everything measured up to that moment.
        """
        with open(args.out, 'w') as f:
            json.dump(dict(device=str(device),
                           gpu=torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
                           torch=torch.__version__,
                           complete=False, failures=failures, results=results), f, indent=2)

    for model_name in [m.strip() for m in args.models.split(',')]:
        n_per_pass = PROFILES_PER_PASS[model_name]
        print('=' * 78)
        print('%s   (%d profile%s per forward pass)'
              % (model_name, n_per_pass, '' if n_per_pass == 1 else 's'))
        print('=' * 78)
        print('%8s %12s %12s %14s %12s' %
              ('batch', 'ms/pass', 'ms/profile', 'profiles/s', 'peak GB'))
        print('-' * 62)

        try:
            model, config = build(model_name, args.pretrained, device)
        except Exception as e:
            print('   could not load: %s\n' % e)
            failures.append((model_name, None, 'load: %s' % e))
            continue

        for batch in batches:
            if device.type == 'cuda':
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            try:
                call_args = make_inputs(model_name, config, batch, device)
                ms, sd, iters = time_batch(model, model_name, call_args,
                                           args.warmup_seconds, args.min_iters, args.max_iters)
            except RuntimeError as e:
                if 'out of memory' in str(e).lower():
                    print('%8d   out of memory -- stopping the sweep here' % batch)
                    if device.type == 'cuda':
                        torch.cuda.empty_cache()
                    break
                # Anything else -- a shape mismatch, a missing attribute -- is a
                # bug in this script's input construction for THIS architecture.
                # Report it and move to the next model rather than aborting: one
                # such bug in the CGAN branch previously cost us the CGAN, LSTM,
                # CMLP and CLSTM sweeps in a job that had already run for an hour.
                print('%8d   FAILED: %s' % (batch, e))
                print('           skipping the rest of %s' % model_name)
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
                failures.append((model_name, batch, str(e)))
                break
            except Exception as e:                       # noqa: BLE001
                print('%8d   FAILED: %s: %s' % (batch, type(e).__name__, e))
                print('           skipping the rest of %s' % model_name)
                failures.append((model_name, batch, '%s: %s' % (type(e).__name__, e)))
                break

            n_profiles = batch * n_per_pass
            ms_per_profile = ms / n_profiles
            per_sec = 1000.0 / ms_per_profile
            peak_gb = (torch.cuda.max_memory_allocated() / 1024 ** 3
                       if device.type == 'cuda' else float('nan'))

            print('%8d %12.4f %12.6f %14.0f %12.2f'
                  % (batch, ms, ms_per_profile, per_sec, peak_gb))

            results.append(dict(model=model_name, batch=batch,
                                profiles_per_pass=n_per_pass,
                                ms_per_pass=round(ms, 5), ms_std=round(sd, 5),
                                ms_per_profile=round(ms_per_profile, 8),
                                profiles_per_second=round(per_sec, 1),
                                complete_sets_per_second=round(per_sec / 4.0, 1)
                                if n_per_pass == 4 else None,
                                peak_gb=round(peak_gb, 3) if peak_gb == peak_gb else None,
                                iterations=iters))
            save()
        print()

    if device.type == 'cuda':
        print('clocks after the sweep: %s' % gpu_clock())

    with open(args.out, 'w') as f:
        json.dump(dict(device=str(device),
                       gpu=torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
                       torch=torch.__version__,
                       complete=not failures, failures=failures, results=results), f, indent=2)
    print('\nwrote %s' % args.out)

    if failures:
        print('\n%d architecture(s) did not sweep cleanly:' % len(failures))
        for name, batch, msg in failures:
            print('   %-6s %-8s %s' % (name, batch if batch is not None else '-', msg))

    # the two numbers the papers actually need
    coupled = [r for r in results if r['profiles_per_pass'] == 4]
    if coupled:
        best = max(coupled, key=lambda r: r['profiles_per_second'])
        print('\nBest coupled-model throughput: %s at batch %d'
              % (best['model'], best['batch']))
        print('   %.0f profiles/s = %.0f complete profile sets/s'
              % (best['profiles_per_second'], best['profiles_per_second'] / 4.0))
        print('   i.e. a catalogue of 10^5 sources in %.1f s'
              % (1e5 / (best['profiles_per_second'] / 4.0)))


if __name__ == '__main__':
    main()
