"""
Regenerate the profile comparison figures and the matching appendix parameter
tables for both ML-RT papers.

Why the hard-coded sample indices: the figures in the drafts were made from
training runs whose data products no longer exist. The
test set, however, is identical for every run on 053_data_set, because the
split is seeded (SHUFFLE_SEED = 42 in common/settings_parameters.py). The
indices below were recovered from the parameter values printed in the titles of
the original figures, so the new figures show the same physical cases, produced
by the surviving production runs -- which are also the runs every number in
both papers is quoted from.

Usage:
    cd etc
    python regenerate_paper_figures.py            # write into ../paper_figures/
    python regenerate_paper_figures.py --draft-1 /path/to/ML-RT-1 \
                                       --draft-2 /path/to/ML-RT-2
                                                  # write straight into the
                                                  # LaTeX source trees
    python regenerate_paper_figures.py --dry-run  # list what would be done
"""

import argparse
import os
import os.path as osp
import shutil
import sys
import tempfile

sys.path.append(osp.join(osp.dirname(osp.abspath(__file__)), '..', 'src'))

from common.analysis import (analysis_auto_plot_profiles, csv_to_latex_table,  # noqa: E402
                             analysis_parameter_space_plot, analysis_error_density_plot)
from common.utils import utils_load_config                                    # noqa: E402
from common.settings import PLOT_DIR, DATA_PRODUCTS_DIR                       # noqa: E402


HERE = osp.dirname(osp.abspath(__file__))
PRODUCTION_RUNS = osp.join(HERE, '..', 'paper_data', 'production_runs')

# Output directories, mirroring the layout of the LaTeX sources of the two
# papers. Override with --draft-1 / --draft-2 to write straight into a checkout
# of the paper sources.
DRAFT_1_DEFAULT = osp.join(HERE, '..', 'paper_figures', 'ML-RT-1')
DRAFT_2_DEFAULT = osp.join(HERE, '..', 'paper_figures', 'ML-RT-2')
DRAFT_1 = osp.join(DRAFT_1_DEFAULT, 'figures', 'best_results')
DRAFT_2 = osp.join(DRAFT_2_DEFAULT, 'images', 'best_results')


# -----------------------------------------------------------------
#  What to regenerate.
#
#  run            production run supplying model output and ground truth
#  indices        test set indices, in the order the panels appear in the paper.
#                 Where a caption claims the first row is reproduced well and the
#                 later rows are not, these are sorted best-to-worst by the MSE of
#                 the run named above -- re-sort them if you change the run.
#  table_indices  subset listed in the parameter table. Omit to list all of
#                 'indices'. Used where the first entry is a main text figure
#                 whose parameters are already given in its own caption.
#  figure_ref     LaTeX label of the figure the parameter table belongs to
#  destination    where the PDFs and the table are copied to
# -----------------------------------------------------------------
JOBS = [
    dict(name='Paper 1 -- MLP, hydrogen',
         run='production_MLP_MSE_H',
         indices=[2917, 1089, 3026, 868, 1857, 1346, 2275],
         table_indices=[1089, 3026, 868, 1857, 1346, 2275],
         figure_ref='fig:mlp_more_H_profile_examples',
         destination=osp.join(DRAFT_1, 'MLP1')),

    dict(name='Paper 1 -- MLP, temperature',
         run='production_MLP_MSE_T',
         indices=[1484, 2535, 1433, 3396, 2452, 783, 885],
         table_indices=[2535, 1433, 3396, 2452, 783, 885],
         figure_ref='fig:mlp_more_T_profile_examples',
         destination=osp.join(DRAFT_1, 'MLP1')),

    dict(name='Paper 2 -- CGAN, hydrogen',
         run='production_CGAN_MSE_H',
         indices=[2213, 3700, 3080, 2519, 2825, 1024],
         figure_ref='fig:cgan_more_H_profile_examples',
         destination=osp.join(DRAFT_2, 'CGAN')),

    dict(name='Paper 2 -- CGAN, temperature',
         run='production_CGAN_MSE_T',
         indices=[3793, 3969, 1330, 3992, 2583, 2219],
         figure_ref='fig:cgan_more_T_profile_examples',
         destination=osp.join(DRAFT_2, 'CGAN')),

    dict(name='Paper 2 -- LSTM, hydrogen',
         run='production_LSTM_MSE_H',
         indices=[449, 3793, 2326, 1346, 1035, 3969],
         figure_ref='fig:lstm_more_H_profile_examples',
         destination=osp.join(DRAFT_2, 'LSTM')),

    dict(name='Paper 2 -- LSTM, temperature',
         run='production_LSTM_MSE_T',
         indices=[137, 2925, 3591, 3199, 3725, 783],
         figure_ref='fig:lstm_more_T_profile_examples',
         destination=osp.join(DRAFT_2, 'LSTM')),

    dict(name='Paper 2 -- CVAE, hydrogen',
         run='production_CVAE_MSE_H',
         indices=[3815, 2261, 844, 2091, 350, 1857],
         figure_ref='fig:cvae_more_H_profile_examples',
         destination=osp.join(DRAFT_2, 'CVAE')),

    dict(name='Paper 2 -- CVAE, temperature',
         run='production_CVAE_MSE_T',
         indices=[1542, 586, 2375, 315, 3598, 1485],
         figure_ref='fig:cvae_more_T_profile_examples',
         destination=osp.join(DRAFT_2, 'CVAE')),

    # NOTE: the CMLP figures in the paper come from the DTW run, the best
    # surviving coupled MLP run. The data products of an earlier, longer MSE
    # run (4355 epochs) were lost and are not part of paper_data/.
    dict(name='Paper 2 -- CMLP, coupled',
         run='production_CMLP_DTW_C',
         indices=[3855, 2605, 2292, 2104, 958, 3937],
         figure_ref='fig:cmlp_more_profile_examples',
         destination=osp.join(DRAFT_2, 'CMLP')),

    dict(name='Paper 2 -- CLSTM, coupled',
         run='production_CLSTM_DTW_C',
         indices=[2927, 1374, 55, 2242, 3147, 361],
         figure_ref='fig:clstm_more_profile_examples',
         destination=osp.join(DRAFT_2, 'CLSTM')),
]


# -----------------------------------------------------------------
#  Parameter space and error distribution figures.
#
#  These are not restyled, but they have to come from the same runs as the
#  profile figures above, otherwise the epoch numbers quoted in the captions
#  disagree between figures of the same paper.
# -----------------------------------------------------------------
SUPPORTING_JOBS = [
    dict(name='Paper 1 -- MLP MSE hydrogen', run='production_MLP_MSE_H',
         parameter_space=True, error_density=True,
         destination=osp.join(DRAFT_1, 'MLP1')),
    dict(name='Paper 1 -- MLP MSE temperature', run='production_MLP_MSE_T',
         parameter_space=True, error_density=True,
         destination=osp.join(DRAFT_1, 'MLP1')),
    dict(name='Paper 1 -- MLP DTW hydrogen', run='production_MLP_DTW_H',
         parameter_space=False, error_density=True,
         destination=osp.join(DRAFT_1, 'frequency_density')),
    dict(name='Paper 1 -- MLP DTW temperature', run='production_MLP_DTW_T',
         parameter_space=False, error_density=True,
         destination=osp.join(DRAFT_1, 'frequency_density')),
    dict(name='Paper 2 -- CVAE MSE temperature', run='production_CVAE_MSE_T',
         parameter_space=True, error_density=False,
         destination=osp.join(DRAFT_2, 'CVAE')),
]


def stage_run(run_path, staging_root):
    """
    Builds a throwaway run directory that points at the real data products, so
    the plotting routines never write into paper_data/.
    """

    staged = osp.join(staging_root, osp.basename(run_path))
    os.makedirs(osp.join(staged, PLOT_DIR), exist_ok=True)

    # a run can appear in both JOBS and SUPPORTING_JOBS, so only stage it once
    link = osp.join(staged, DATA_PRODUCTS_DIR)
    if not osp.lexists(link):
        os.symlink(osp.abspath(osp.join(run_path, DATA_PRODUCTS_DIR)), link)
    shutil.copy(osp.join(run_path, 'config.dict'), staged)

    return staged


def run_job(job, staging_root, dry_run=False):

    run_path = osp.join(PRODUCTION_RUNS, job['run'])

    print('\n' + '=' * 70)
    print('%s   [%s]' % (job['name'], job['run']))
    print('=' * 70)

    if not osp.isdir(run_path):
        print('  SKIPPED: %s does not exist' % run_path)
        return 0

    if dry_run:
        print('  would plot indices %s' % job['indices'])
        print('  would write to     %s' % osp.normpath(job['destination']))
        return 0

    staged = stage_run(run_path, staging_root)
    config = utils_load_config(staged)

    # 'production_CGAN_MSE_H' -> 'CGAN'. Passed explicitly because the archived
    # CGAN configs have no config.model entry.
    model_name = job['run'].split('_')[1]

    analysis_auto_plot_profiles(config, base_path=staged, prefix='best',
                                sample_indices=job['indices'], model_name=model_name)
    table = csv_to_latex_table(config, base_path=staged, prefix='best',
                               row_filter=job.get('table_indices'),
                               figure_ref=job['figure_ref'], model_name=model_name)

    os.makedirs(job['destination'], exist_ok=True)

    copied = 0
    for entry in sorted(os.listdir(osp.join(staged, PLOT_DIR))):
        if entry.endswith('.pdf') or entry == osp.basename(table):
            shutil.copy(osp.join(staged, PLOT_DIR, entry), job['destination'])
            copied += 1

    print('  copied %d files to %s' % (copied, osp.normpath(job['destination'])))

    return copied


def run_supporting_job(job, staging_root, dry_run=False):

    run_path = osp.join(PRODUCTION_RUNS, job['run'])

    print('\n' + '=' * 70)
    print('%s   [%s]' % (job['name'], job['run']))
    print('=' * 70)

    if not osp.isdir(run_path):
        print('  SKIPPED: %s does not exist' % run_path)
        return 0

    wanted = [n for n, on in (('parameter space', job['parameter_space']),
                              ('error density', job['error_density'])) if on]

    if dry_run:
        print('  would produce: %s' % ', '.join(wanted))
        print('  would write to %s' % osp.normpath(job['destination']))
        return 0

    staged = stage_run(run_path, staging_root)
    config = utils_load_config(staged)

    if job['parameter_space']:
        analysis_parameter_space_plot(config, base_path=staged, prefix='best')
    if job['error_density']:
        analysis_error_density_plot(config, base_path=staged, prefix='best')

    os.makedirs(job['destination'], exist_ok=True)

    copied = 0
    for entry in sorted(os.listdir(osp.join(staged, PLOT_DIR))):
        if entry.endswith('.png') or entry.endswith('.pdf'):
            shutil.copy(osp.join(staged, PLOT_DIR, entry), job['destination'])
            copied += 1

    print('  copied %d files to %s' % (copied, osp.normpath(job['destination'])))

    return copied


def main():

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dry-run', action='store_true',
                        help='show what would be produced without writing anything')
    parser.add_argument('--profiles-only', action='store_true',
                        help='skip the parameter space and error density figures')
    parser.add_argument('--draft-1', default=DRAFT_1_DEFAULT,
                        help='paper 1 draft directory (default: %(default)s)')
    parser.add_argument('--draft-2', default=DRAFT_2_DEFAULT,
                        help='paper 2 draft directory (default: %(default)s)')
    args = parser.parse_args()

    # retarget the destinations if the caller pointed at other draft directories
    for job in JOBS + SUPPORTING_JOBS:
        job['destination'] = (job['destination']
                              .replace(DRAFT_1_DEFAULT, args.draft_1)
                              .replace(DRAFT_2_DEFAULT, args.draft_2))

    staging_root = tempfile.mkdtemp(prefix='ml-rt-figures-')
    total = 0

    try:
        for job in JOBS:
            total += run_job(job, staging_root, dry_run=args.dry_run)
        if not args.profiles_only:
            for job in SUPPORTING_JOBS:
                total += run_supporting_job(job, staging_root, dry_run=args.dry_run)
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)

    print('\nDone. %d files written.\n' % total)


if __name__ == '__main__':
    main()
