import numpy as np
import os.path as osp
import heapq
import sys; sys.path.append('..')
import csv
import os

from common.utils import utils_load_config, utils_make_sample_id, utils_sample_id_to_latex
from common.plot import *
from common.settings import DATA_PRODUCTS_DIR, PLOT_DIR, PLOT_FILE_TYPE
from common.settings_parameters import p5_names_latex, p8_names_latex

# -----------------------------------------------------------------
# Purpose of the functions below is to automatically run the data
# products through the plotting routines (after a training run)
# and make sure the plots are placed in the corresponding PLOT_DIR
# directories.
# -----------------------------------------------------------------


def analysis_get_model_name(config, model_name=None):
    """
    Returns the architecture name used to build sample IDs.

    Order of preference: an explicit override, then config.model, then the
    run directory path. The last case covers the archived CGAN runs, whose
    configs predate config.model being set (the CGAN is parametrised by
    gen_model / dis_model instead).

    Args:
        config: user config object
        model_name: explicit override, wins over everything else

    Returns:
        architecture name, e.g. 'MLP1', 'CGAN', 'CMLP'
    """

    if model_name:
        return model_name

    model = getattr(config, 'model', None)
    if model:
        return model

    # look for a 'production_<ARCH>_...' component anywhere in the run path
    out_dir = getattr(config, 'out_dir', '') or ''
    for part in reversed(out_dir.rstrip('/').split(osp.sep)):
        if part.startswith('production_'):
            fields = part.split('_')
            if len(fields) > 1:
                return fields[1]

    return 'UNKNOWN'


def analysis_loss_plot(config, gan=False):
    """
    Function to load and plot the training and validation loss data and pass it to the plot function.

    Args:
        config:  user config object
        gan:  bool to indicate if a GAN was used?

    Returns:
        Nothing
    """

    data_dir_path = osp.join(config.out_dir, DATA_PRODUCTS_DIR)
    plot_dir_path = osp.join(config.out_dir, PLOT_DIR)

    if not gan:
        if config.profile_type == 'C':
            train_loss_file = 'train_avg_loss_%s_%d_epochs.npy' % (config.profile_type, config.n_epochs)
            val_loss_file = 'val_avg_loss_%s_%d_epochs.npy' % (config.profile_type, config.n_epochs)
        else:
            train_loss_file = 'train_loss_%s_%d_epochs.npy' % (config.profile_type, config.n_epochs)
            val_loss_file = 'val_loss_%s_%d_epochs.npy' % (config.profile_type, config.n_epochs)

        loss_1 = np.load(osp.join(data_dir_path, train_loss_file))
        loss_2 = np.load(osp.join(data_dir_path, val_loss_file))
        loss_3 = None

    else:
        gen_loss_file = 'G_train_loss_%s_%d_epochs.npy' % (config.profile_type, config.n_epochs)
        dis_loss_real_file = 'D_train_real_loss_%s_%d_epochs.npy' % (config.profile_type, config.n_epochs)
        dis_loss_fake_file = 'D_train_fake_loss_%s_%d_epochs.npy' % (config.profile_type, config.n_epochs)

        loss_1 = np.load(osp.join(data_dir_path, gen_loss_file))
        loss_2 = np.load(osp.join(data_dir_path, dis_loss_real_file))
        loss_3 = np.load(osp.join(data_dir_path, dis_loss_fake_file))

    plot_loss_function(lf1=loss_1,
                       lf2=loss_2,
                       lf3=loss_3,
                       epoch=config.n_epochs,
                       lr=config.lr,
                       output_dir=plot_dir_path,
                       profile_type=config.profile_type,
                       file_type=PLOT_FILE_TYPE,
                       gan=gan
                       )


# -----------------------------------------------------------------
# Automatically plot test profiles
# -----------------------------------------------------------------
def analysis_auto_plot_profiles(config, k=5, base_path=None, prefix='test', epoch=None,
                                sample_indices=None, model_name=None):
    """
    Function to load the test set inference results, compute the MSE using the ground truth, and pass a
    selected number of best and worst profiles to a plotting routing.

    Args:
        config: User config object
        k: number of best / worst examples to plot
        base_path: path to training run (can supersede path in config object  )
        prefix:  'best' or 'test'
        epoch: epoch of the output file
        model_name: optional architecture name override, see analysis_get_model_name()
        sample_indices: optional list of test set indices to plot instead of the
                        k best and k worst. Use this to reproduce a specific
                        figure, the test set is identical across all runs
                        because the split is seeded (see settings_parameters).

    Returns:
        Nothing

    """

    if base_path is not None:
        data_dir_path = osp.join(base_path, DATA_PRODUCTS_DIR)
        plot_dir_path = osp.join(base_path, PLOT_DIR)
    else:
        data_dir_path = osp.join(config.out_dir, DATA_PRODUCTS_DIR)
        plot_dir_path = osp.join(config.out_dir, PLOT_DIR)

    if prefix == 'test':
        epoch = epoch
    elif prefix == 'best':
        epoch = config.best_epoch

    parameter_true_file = prefix + ('_parameters_%s_%d_epochs.npy' % (config.profile_type, epoch))
    profiles_true_file = prefix + ('_profiles_true_%s_%d_epochs.npy' % (config.profile_type, epoch))
    profiles_gen_file = prefix + ('_profiles_gen_%s_%d_epochs.npy' % (config.profile_type, epoch))
    parameter_filename = prefix + ('_sample_parameters_%s_%d_epochs.txt' % (config.profile_type, epoch))

    model_name = analysis_get_model_name(config, model_name)

    # 1. remove old parameter files
    parameter_filepath = osp.join(plot_dir_path, parameter_filename)
    if osp.exists(parameter_filepath):
        os.remove(parameter_filepath)

    parameters = np.load(osp.join(data_dir_path, parameter_true_file))
    profiles_true = np.load(osp.join(data_dir_path, profiles_true_file))
    profiles_gen = np.load(osp.join(data_dir_path, profiles_gen_file))

    # 2. compute MSE
    if config.profile_type == 'C':
        mse_array = (np.square((profiles_true) - (profiles_gen))).mean(axis=(2, 1))
    else:
        mse_array = (np.square((profiles_true) - (profiles_gen))).mean(axis=1)

    log_mse_array = np.log10(mse_array + 1e-11)

    # 3. decide which samples to plot: either the caller's selection, or the
    #    k largest and k smallest MSE values and their respective indexes
    if sample_indices is not None:
        selections = [('hand-picked', list(sample_indices))]
    else:
        selections = [
            ('%d highest MSE' % k, heapq.nlargest(k, range(len(log_mse_array)), log_mse_array.take)),
            ('%d lowest MSE' % k, heapq.nsmallest(k, range(len(log_mse_array)), log_mse_array.take)),
        ]

    # 4. plot them
    for description, index_list in selections:

        print('Producing profile plot(s) for %s' % description)

        for i, index in enumerate(index_list):
            print('{:3d} \t ID = {:s} \t log10(MSE) = {:.4e} \t parameters: {}'.format(
                i,
                utils_make_sample_id(model_name, config.profile_type, index),
                log_mse_array[index],
                parameters[index]))

            plot_profile_single_new(profile_true=profiles_true[index],
                                    profile_inferred=profiles_gen[index],
                                    n_epoch=epoch,
                                    output_dir=plot_dir_path,
                                    profile_type=config.profile_type,
                                    prefix=prefix,
                                    sample_index=index,
                                    parameter_filename=parameter_filename,
                                    parameters=parameters[index],
                                    file_type=PLOT_FILE_TYPE,
                                    model_name=model_name
                                    )


# -----------------------------------------------------------------
#  generate parameter space plots
# -----------------------------------------------------------------
def analysis_parameter_space_plot(config, base_path=None, prefix='test', epoch=None):
    """
     Function to load the test set inference results and pass them on to a plot function that visualises the
     error - parameter space relationship.

    Args:
        config: User config object
        base_path: path to training run (can supersede path in config object  )
        prefix:  'best' or 'test'
        epoch: epoch of the output file

    Returns:
        Nothing

    """

    print('Producing parameter space - MSE plot')

    # 1. read data
    if base_path is not None:
        data_dir_path = osp.join(base_path, DATA_PRODUCTS_DIR)
        plot_dir_path = osp.join(base_path, PLOT_DIR)
    else:
        data_dir_path = osp.join(config.out_dir, DATA_PRODUCTS_DIR)
        plot_dir_path = osp.join(config.out_dir, PLOT_DIR)

    if prefix == 'test':
        epoch = epoch
    elif prefix == 'best':
        epoch = config.best_epoch

    parameter_true_file = prefix + ('_parameters_%s_%d_epochs.npy' % (config.profile_type, epoch))
    profiles_true_file = prefix + ('_profiles_true_%s_%d_epochs.npy' % (config.profile_type, epoch))
    profiles_gen_file = prefix + ('_profiles_gen_%s_%d_epochs.npy' % (config.profile_type, epoch))

    parameters = np.load(osp.join(data_dir_path, parameter_true_file))
    profiles_true = np.load(osp.join(data_dir_path, profiles_true_file))
    profiles_gen = np.load(osp.join(data_dir_path, profiles_gen_file))

    plot_parameter_space_mse(parameters=parameters,
                             profiles_true=profiles_true,
                             profiles_gen=profiles_gen,
                             profile_type=config.profile_type,
                             n_epoch=epoch,
                             output_dir=plot_dir_path,
                             prefix=prefix,
                             file_type='png'   # pdf makes no sense here
                             )


# -----------------------------------------------------------------
#  generate error density plots
# -----------------------------------------------------------------
def analysis_error_density_plot(config, base_path=None, prefix='test', epoch=None, add_title=True):
    """
    Function to load the test set inference results and pass them on to a plot function that
    visualises the error distribution.

    Args:
        config: User config object
        base_path: path to training run (can supersede path in config object  )
        prefix:  'best' or 'test'
        epoch: epoch of the output file
        add_title: pass a plot title to the plot function

    Returns:
        Nothing
    """

    print('Producing error density - MSE plot')

    # 1. read data
    if base_path is not None:
        data_dir_path = osp.join(base_path, DATA_PRODUCTS_DIR)
        plot_dir_path = osp.join(base_path, PLOT_DIR)
    else:
        data_dir_path = osp.join(config.out_dir, DATA_PRODUCTS_DIR)
        plot_dir_path = osp.join(config.out_dir, PLOT_DIR)

    if prefix == 'test':
        epoch = epoch
        if epoch is None:
            print('Error: no argument provided for epoch to analysis_error_density_plot(). Exiting')
            exit(1)
    elif prefix == 'best':
        epoch = config.best_epoch

    profiles_true_file = prefix + ('_profiles_true_%s_%d_epochs.npy' % (config.profile_type, epoch))
    profiles_gen_file = prefix + ('_profiles_gen_%s_%d_epochs.npy' % (config.profile_type, epoch))

    profiles_true = np.load(osp.join(data_dir_path, profiles_true_file))
    profiles_gen = np.load(osp.join(data_dir_path, profiles_gen_file))

    plot_error_density_mse(profiles_true=profiles_true,
                           profiles_gen=profiles_gen,
                           n_epoch=epoch,
                           config=config,
                           output_dir=plot_dir_path,
                           prefix=prefix,
                           add_title=add_title,
                           file_type=PLOT_FILE_TYPE
                           )

# -----------------------------------------------------------------
#  generate latex table from the ASCII file with the sample parameters
# -----------------------------------------------------------------
def csv_to_latex_table(config, row_filter=None, base_path=None, prefix='best', headers=None,
                       epoch=None, caption=None, label=None, figure_ref=None, table_env='table*',
                       model_name=None):

    """
    Reads the sample parameter file written by plot_profile_single_new() and
    turns it into a drop-in LaTeX table for the paper appendix. The IDs in the
    first column are the same ones printed in the figure titles.

    Args:
        config: User config object
        row_filter: optional list of sample IDs or test set indices to include.
                    None (default) includes every row of the file.
        base_path: path to training run (can supersede path in config object)
        prefix: 'best' or 'test'
        headers: Column headers in LaTeX format. Defaults to the parameter
                 names matching config.n_parameters.
        epoch: epoch of the output file
        caption: table caption. A default naming the figure is used if omitted.
        label: LaTeX label. Derived from the model and profile type if omitted.
        figure_ref: label of the figure this table belongs to, e.g.
                    'fig:mlp_more_H_profile_examples'. Referenced in the caption
                    so table and multi-panel figure stay linked in the text.
        model_name: optional architecture name override, must match the one
                    used when the figures were produced
        table_env: 'table*' (default, full page width) or 'table'. The eight
                   parameter columns do not fit a single column in a two column
                   layout.

    Returns:
        Path of the file the table was written to.
    """

    # Config
    if base_path is not None:
        plot_dir_path = osp.join(base_path, PLOT_DIR)
    else:
        plot_dir_path = osp.join(config.out_dir, PLOT_DIR)

    epoch = epoch if prefix == 'test' else config.best_epoch

    sample_parameters_path = '%s_sample_parameters_%s_%d_epochs.txt' % (prefix, config.profile_type, epoch)
    file_path = osp.join(plot_dir_path, sample_parameters_path)

    if not os.path.exists(file_path):
        raise FileNotFoundError('File %s not found. Run analysis_auto_plot_profiles() first.' % file_path)

    model_name = analysis_get_model_name(config, model_name)

    # Remove old latex table file
    table_filepath = file_path.replace('.txt', '_latexTable.tex')
    if os.path.exists(table_filepath):
        os.remove(table_filepath)

    # Column headers. The file holds one ID column plus the RT parameters.
    if headers is None:
        headers = p5_names_latex if getattr(config, 'n_parameters', 8) == 5 else p8_names_latex
    headers = ['ID'] + ['$%s$' % h for h in headers]

    # Accept either sample IDs or bare test set indices in the row filter
    if row_filter is not None:
        wanted = set()
        for entry in row_filter:
            wanted.add(str(entry))
            wanted.add(utils_make_sample_id(model_name, config.profile_type, entry)
                       if str(entry).lstrip('-').isdigit() else str(entry))
    else:
        wanted = None

    rows = []
    with open(file_path, 'r') as f:
        for row in csv.reader(f):
            if not row:
                continue
            sample_id = row[0].strip()
            if wanted is not None and sample_id not in wanted:
                continue
            rows.append([utils_sample_id_to_latex(sample_id)] +
                        ['%.3f' % float(value) for value in row[1:]])

    if not rows:
        raise ValueError('No rows selected from %s (row_filter=%r)' % (file_path, row_filter))

    # Build the table
    if caption is None:
        caption = ('Input parameters of the radiative transfer simulations for the profiles shown in '
                   'Figure~\\ref{%s}.' % figure_ref if figure_ref else
                   'Input parameters of the radiative transfer simulations for the profiles shown above.')
    if label is None:
        # strip the version digits the same way utils_make_sample_id() does, so
        # the label does not depend on whether 'MLP' or 'MLP1' was passed in
        architecture = str(model_name).rstrip('0123456789') or str(model_name)
        label = 'tab:params_%s_%s' % (architecture.lower(), config.profile_type.lower())

    out = []
    out.append('\\begin{%s}' % table_env)
    out.append('    \\centering')
    out.append('    \\caption{%s}' % caption)
    out.append('    \\label{%s}' % label)
    out.append('    \\begin{tabular}{l%s}' % ('c' * (len(headers) - 1)))
    out.append('    \\hline')
    out.append('    ' + ' & '.join(headers) + ' \\\\')
    out.append('    \\hline')
    for row in rows:
        out.append('    ' + ' & '.join(row) + ' \\\\')
    out.append('    \\hline')
    out.append('    \\end{tabular}')
    out.append('\\end{%s}' % table_env)

    with open(table_filepath, 'w') as f:
        f.write('\n'.join(out) + '\n')

    print('Wrote LaTeX table (%d rows) to:\t%s' % (len(rows), table_filepath))

    return table_filepath

# -----------------------------------------------------------------
#  run the following if this file is called directly
# -----------------------------------------------------------------
if __name__ == '__main__':

    print('Hello there! Let\'s analyse some results\n')
    
    # Maybe add your own array here.
    # production_runs_path = '../test/production/production_runs/'
    production_runs_path = '../../paper_data/production_runs'

    best_runs = [
        # 'production_CGAN_MSE_H',
        # 'production_CGAN_MSE_T',
        # 'production_MLP_MSE_H',
        # 'production_MLP_MSE_T',
        # 'production_MLP_DTW_H',
        # 'production_MLP_DTW_T',
        # 'production_LSTM_MSE_H',
        # 'production_LSTM_MSE_T',
        # 'production_LSTM_DTW_H',
        # 'production_LSTM_DTW_T',
        'production_CVAE_MSE_H',
        'production_CVAE_MSE_T',
        # 'production_CVAE_DTW_H',
        # 'production_CVAE_DTW_T',
        'production_CMLP_MSE_C',
        # 'production_CMLP_DTW_C',
        # 'production_CLSTM_MSE_C',
        # 'production_CLSTM_DTW_C'
    ]
    
    for run in best_runs:
        path = osp.join(production_runs_path, run)
        config = utils_load_config(path)

        # analysis_error_density_plot(config, base_path=path, prefix='best')
        analysis_auto_plot_profiles(config, k=5, base_path=path, prefix='best')

        # Usage example for latex table creation
        # headers = p8_names_latex  # Example headers
        # row_filter = [3536, 2077, 560]  # List of IDs to include in the table
        # csv_to_latex_table(config, row_filter, base_path=path, prefix='best', headers=headers)

    print('\n Completed! \n')
