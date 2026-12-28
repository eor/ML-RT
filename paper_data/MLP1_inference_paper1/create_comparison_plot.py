"""
Inference test runs of paper 1 (Table 4): compare the fully trained MLP1 models
(x_HII and T) with STARDUST for four parameter vectors that were not part of
the training or test sets.

Produces the combined figure of the paper,

    inference_test_runs_2x2.pdf

with runs (1)-(3) in the left column and the time evolution of run (4) in the
right column. The plotting itself lives in src/common/plot.py
(plot_inference_test_runs), so this script only loads the arrays.

Inputs, all in this directory:
    inference_123_{H,T}.npy     network output for runs (1)-(3), shape (3, 1500)
    inference_4_{H,T}.npy       network output for run (4) at 5 ages, shape (5, 1500)
    run_{1,2,3}_profile_*.npy   STARDUST profiles for runs (1)-(3)
    run_4_t{4,8,12,16,20}_*.npy STARDUST profiles for run (4)

The inference_*.npy files are written by src/inference_paper1.py; the STARDUST
profiles were converted from the solver output with etc/convert_profile_to_npy.py.

Usage:
    python create_comparison_plot.py                # the figure used in the paper
    python create_comparison_plot.py --layout 4x1   # stacked alternative
"""

import argparse
import os
import os.path as osp
import sys

import numpy as np

HERE = osp.dirname(osp.abspath(__file__))
sys.path.append(osp.join(HERE, '..', '..', 'src'))

from common.plot import plot_inference_test_runs      # noqa: E402

RUN_4_AGES = (4, 8, 12, 16, 20)       # Myr


def load_test_runs(base_dir=HERE):
    """Return the eight arrays plot_inference_test_runs() expects, as a dict."""

    def load(name):
        return np.load(osp.join(base_dir, name))

    return dict(
        sim_123_H=np.stack([load('run_%d_profile_HII.npy' % i) for i in (1, 2, 3)]),
        sim_123_T=np.stack([load('run_%d_profile_T.npy' % i) for i in (1, 2, 3)]),
        sim_4_H=np.stack([load('run_4_t%d_profile_HII.npy' % t) for t in RUN_4_AGES]),
        sim_4_T=np.stack([load('run_4_t%d_profile_T.npy' % t) for t in RUN_4_AGES]),
        inf_123_H=load('inference_123_H.npy'),
        inf_123_T=load('inference_123_T.npy'),
        inf_4_H=load('inference_4_H.npy'),
        inf_4_T=load('inference_4_T.npy'),
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--layout', choices=('2x2', '4x1'), default='2x2',
                        help='2x2 is the figure used in the paper (default)')
    parser.add_argument('--out_dir', default=HERE, help='where to write the figure')
    parser.add_argument('--file_type', default='pdf')
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # 2x2: one column, near-square panels. 4x1: one column, wide stacked panels.
    aspect = 1.05 if args.layout == '2x2' else 3.0

    plot_inference_test_runs(layout=args.layout, width=3.54, aspect=aspect,
                             font_size=6.5, line_width=0.8,
                             output_dir=args.out_dir, file_type=args.file_type,
                             **load_test_runs())
