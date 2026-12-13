import os
import os.path as osp
import numpy as np
import random

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib as mpl
from matplotlib import rc
import seaborn as sns

import sys; sys.path.append('..')
from common.settings_parameters import p5_names_latex, p8_names_latex, p5_limits, p8_limits
from common.utils import utils_compute_mse, utils_compute_dtw, utils_get_current_timestamp
from common.utils import utils_make_sample_id


# -----------------------------------------------------------------
#  Static matplotlib settings
# -----------------------------------------------------------------
matplotlib.use('Agg')
mpl.rc('text', usetex=True)


# -----------------------------------------------------------------
#  Plot loss functions (average loss for training & validation)
# -----------------------------------------------------------------
def plot_loss_function(lf1, lf2, lf3, epoch, lr,
                       output_dir='./',
                       profile_type='H',
                       file_type='png',
                       gan=False):

    print('Producing loss function plot:')

    fig, ax = plt.subplots(figsize=(7, 5))
    rc('font', family='serif')
    rc('text', usetex=True)

    if gan:
        ax.plot(lf1, lw=1.5, c='orange', label='Generator')
        ax.plot(lf2, lw=1.5, c='teal', label=r'Discriminator\_real')
        ax.plot(lf3, lw=1.5, c='red', label=r'Discriminator\_fake')
    else:
        ax.plot(lf1, lw=1.5, c='red', label='Training')
        ax.plot(lf2, lw=1.5, c='blue', label='Validation')

    ax.set_xlabel(r'$\textrm{Training epoch}$', fontsize=15, labelpad=10)
    ax.set_ylabel(r'$\textrm{Average loss}$', fontsize=15, labelpad=10)

    ax.minorticks_on()
    ax.yaxis.set_ticks_position('both')
    ax.xaxis.set_ticks_position('both')

    ax.set_yscale('log')

    ax.grid(which='major', color='#999999', linestyle='-', linewidth='0.4', alpha=0.4)

    ax.legend(loc='best', frameon=False)

    path = os.path.join(output_dir, '%s_loss_functions_%d_epochs_lr_%5f.%s' % (profile_type, epoch, lr, file_type))

    fig.savefig(path)
    print('Saved plot to:\t%s' % path)


# -----------------------------------------------------------------
# Plot a single profile comparison (ground truth vs inferred)
# -----------------------------------------------------------------
def plot_profile_single(profile_true, profile_inferred, n_epoch, output_dir,
                        profile_type, prefix, profile_order=('H', 'T', 'He_II', 'He_III'),
                        file_type='pdf', parameters=None, add_errors=True, sample_id='', parameter_filename='', model_id=''):

    def get_label_Y(profile_type):
        if profile_type == 'H':
            return r'$\log_{10}(x_{H_{II}}) $'
        elif profile_type == 'T':
            return r'$\log_{10}(T_{\mathrm{kin}}/\mathrm{K}) $'
        elif profile_type == 'He_II':
            return r'$\log_{10}(x_{He_{II}}) $'
        elif profile_type == 'He_III':
            return r'$\log_{10}(x_{He_{III}}) $'
        else:
            return r'Physical Unit'

    # convert inputs to usable forms
    if len(profile_true.shape) != 2:
        profile_true = profile_true[np.newaxis, :]
    if len(profile_inferred.shape) != 2:
        profile_inferred = profile_inferred[np.newaxis, :]

    num_plots = profile_true.shape[0]

    # -----------------------------------------------------------------
    # figure setup
    # -----------------------------------------------------------------
    fig = plt.figure(figsize=(11, 10))
    plt.subplots_adjust(top=0.82)
    
    # compute size of grid, i.e. rows and columns to fit all the plots
    rows = int(np.sqrt(num_plots))
    columns = int(np.ceil(num_plots / rows))
    
    # outer grid for the plots
    outer = gridspec.GridSpec(rows, columns, wspace=0.3, hspace=0.3)

    # -----------------------------------------------------------------
    # font settings
    # -----------------------------------------------------------------
    rc('font', family='serif')
    rc('text', usetex=True)

    if profile_type == 'C':
        font_size_title = 26
        font_size_ticks = 16
        font_size_legends = 12
        font_size_x_y = 18
    else:
        font_size_title = 26
        font_size_ticks = 26
        font_size_legends = 22
        font_size_x_y = 30

    for i in range(num_plots):

        inner = gridspec.GridSpecFromSubplotSpec(2, 1,
                                                 subplot_spec=outer[i],
                                                 wspace=0.1, hspace=0.0,
                                                 height_ratios=[3, 1])

        ax0 = fig.add_subplot(inner[0])
        ax1 = fig.add_subplot(inner[1], sharex=ax0)

        # -----------------------------------------------------------------
        # first plot (true and inferred profiles)
        # -----------------------------------------------------------------
        if np.max(profile_inferred[i]) < 1 and np.abs(np.min(profile_inferred[i])) < 1:
            ax0.set_ylim(-5, 5)

        ax0.plot(profile_true[i], c='green', label='Ground truth')
        ax0.plot(profile_inferred[i], c='orange', label='Inference')

        mse = utils_compute_mse(profile_true[i], profile_inferred[i])
        dtw = utils_compute_dtw(profile_true[i], profile_inferred[i])

        if add_errors:
            ax0.plot([], [], alpha=.0, label='MSE: %e \n DTW: %e' % (mse, dtw))

        ax0.legend(loc=0, frameon=False, prop={'size': font_size_legends})

        # if profile_type is set to combined, get Y_label using profile_order,
        # else, use profile_type directly.
        if profile_type == 'C':
            ax0.set_ylabel(get_label_Y(profile_order[i]), fontsize=font_size_x_y)
        else:
            ax0.set_ylabel(get_label_Y(profile_type), fontsize=font_size_x_y)
        ax0.grid(which='major', color='#999999', linestyle='-', linewidth='0.4', alpha=0.4)
        ax0.tick_params(axis='y', which='both', right=True, top=True, labelsize=font_size_ticks)
        fig.add_subplot(ax0)

        # -----------------------------------------------------------------
        # second plot (diff / relative error)
        # -----------------------------------------------------------------
        absolute_error = profile_true[i] - profile_inferred[i]
        ax1.plot(absolute_error, c='black', label='Absolute error', linewidth=0.6)
        ax1.grid(which='major', color='#999999', linestyle='-', linewidth='0.4', alpha=0.4)
        ax1.set_ylabel(r'Abs error', fontsize=font_size_x_y)
        ax1.set_xlabel(r'Radius $\mathrm{[kpc]}$', fontsize=font_size_x_y)
        ax1.set_xticks(np.arange(0, len(profile_true), step=50), minor=True)
        ax1.tick_params(axis='both', which='both', right=True, top=True, labelsize=font_size_ticks)
    # -----------------------------------------------------------------
    # add parameters as title
    # -----------------------------------------------------------------
    if len(parameters) == 5:
        param_names = p5_names_latex
    else:
        param_names = p8_names_latex

    if parameters is not None and len(parameters) > 0:
        a = ''
        for j in range(len(param_names)):
            # add line break after every 3 parameters are added
            if j != 0 and j % 3 == 0:
                a += '\n'
            # append the parameter with its name and value to title string
            value = parameters[j]
            name = '$' + param_names[j]
            a = a + name + ' = ' + str(value) + '$'
            if j == 2:
                a += r'$\mathrm{Myr}$'
            a += r'\, \, \, '

    fig.suptitle(a, fontsize=font_size_title, y=0.98)

    mse = utils_compute_mse(profile_true, profile_inferred)

    # -----------------------------------------------------------------
    # get MSE and construct file name
    # -----------------------------------------------------------------
    log_mse = np.log10(mse + 1.0e-11)
    file_name = '{:s}_{:s}_profile_epoch_{:d}_logMSE_{:.4e}'.format(profile_type, prefix, n_epoch, log_mse)
    file_name = file_name.replace('.', '_')
    file_name += '.' + file_type

    plt.savefig(os.path.join(output_dir, file_name))
    plt.close('all')


# -----------------------------------------------------------------
# Plot a single profile comparison (ground truth vs inferred), paper style
#
# Single profile types ('H', 'T', 'He_II', 'He_III') produce a one panel
# figure, the coupled models ('C') produce a 2x2 panel figure, one panel per
# tracked physical quantity. The input parameters are not shown in the figure;
# instead the sample is labelled with an ID and the parameters are appended to
# an ASCII file, from which analysis.csv_to_latex_table() builds the parameter
# tables for the paper appendix.
# -----------------------------------------------------------------
def plot_profile_single_new(profile_true, profile_inferred, n_epoch, output_dir,
                            profile_type, prefix, profile_order=('H', 'T', 'He_II', 'He_III'),
                            file_type='pdf', parameters=None, add_errors=True, sample_index=None,
                            parameter_filename='', model_name=''):

    def get_label_Y(profile_type):
        if profile_type == 'H':
            return r'$\log_{10}(x_{\mathrm{H_{II}}})$'
        elif profile_type == 'T':
            return r'$\log_{10}(T_{\mathrm{kin}}/\mathrm{K})$'
        elif profile_type == 'He_II':
            return r'$\log_{10}(x_{\mathrm{He_{II}}})$'
        elif profile_type == 'He_III':
            return r'$\log_{10}(x_{\mathrm{He_{III}}})$'
        else:
            return r'Physical Unit'

    def get_ylims(ptype):
        """Get fixed y-axis limits for consistent scaling"""
        if ptype == 'H':
            return (-6, 0.5)
        elif ptype == 'T':
            return (0, 10)
        elif ptype == 'He_II':
            return (-6, 0.5)
        elif ptype == 'He_III':
            return (-6, 0.5)
        else:
            return None  # Auto-scale

    # Convert inputs to usable forms
    if len(profile_true.shape) != 2:
        profile_true = profile_true[np.newaxis, :]
    if len(profile_inferred.shape) != 2:
        profile_inferred = profile_inferred[np.newaxis, :]

    num_plots = profile_true.shape[0]

    # Sample ID shared by the figure title, the file name, and the parameter
    # table in the appendix. See utils_make_sample_id() to change the format.
    sample_id = utils_make_sample_id(model_name, profile_type, sample_index)

    # Font settings - improved readability
    rc('font', family='serif', size=20)
    rc('text', usetex=True)

    # Check if this is the edge case (combined profiles)
    is_combined = profile_type == 'C'

    if is_combined:
        # Edge case: 2x2 grid for combined profiles
        fig = plt.figure(figsize=(12, 10))
        plt.subplots_adjust(top=0.9, wspace=0.3, hspace=0.4)

        # Create 2x2 grid
        rows, columns = 2, 2
        outer = gridspec.GridSpec(rows, columns, wspace=0.3, hspace=0.4)

        font_size_title = 22
        font_size_ticks = 18
        font_size_legends = 16
        font_size_x_y = 20

    else:
        # Standard case: single plot
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.set_position([0.14, 0.12, 0.8, 0.8])

        font_size_title = 22
        font_size_ticks = 20
        font_size_legends = 18
        font_size_x_y = 22

    for i in range(num_plots):

        if is_combined:
            # Create subplot for combined case
            ax = fig.add_subplot(outer[i])
            current_profile_type = profile_order[i]
        else:
            # Use existing axis for single plot case
            current_profile_type = profile_type

        # Plot ground truth and inferred profiles
        ax.plot(profile_true[i], color='green', linewidth=2.5, label='Ground truth')
        ax.plot(profile_inferred[i], color='orange', linewidth=2.0, label='Inference')

        # Calculate and display error metrics
        mse = utils_compute_mse(profile_true[i], profile_inferred[i])
        dtw = utils_compute_dtw(profile_true[i], profile_inferred[i])

        if add_errors:
            ax.plot([], [], alpha=.0, label='MSE: %.2e\nDTW: %.2e' % (mse, dtw))

        # Set consistent y-axis limits
        ylims = get_ylims(current_profile_type)
        if ylims is not None:
            ax.set_ylim(ylims)

        # Labels and formatting
        ax.set_ylabel(get_label_Y(current_profile_type), fontsize=font_size_x_y, labelpad=10)
        ax.set_xlabel(r'Radius $\mathrm{[kpc]}$', fontsize=font_size_x_y)

        # Grid and ticks
        ax.grid(which='major', color='#999999', linestyle='-', linewidth='0.4', alpha=0.4)
        ax.tick_params(axis='both', which='both', right=True, top=True, labelsize=font_size_ticks)

        # Legend
        ax.legend(loc='best', frameon=False, fontsize=font_size_legends)

    # Title carries the sample ID only, the parameters live in the appendix
    # table. The underscore has to be escaped because usetex is enabled.
    title_text = 'Sample ID: %s' % sample_id.replace('_', r'\_')

    if is_combined:
        fig.suptitle(title_text, fontsize=font_size_title, y=0.95)
    else:
        ax.set_title(title_text, fontsize=font_size_title, pad=20)

    # The file name is the sample ID, so that figures, the ASCII parameter
    # dump, and the appendix table all refer to a sample by the same name.
    file_name = '%s.%s' % (sample_id, file_type)

    # Save plot
    output_path = os.path.join(output_dir, file_name)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close('all')
    print('Saved plot to: %s' % output_path)

    # Append parameters to the ASCII file the appendix tables are built from
    if parameters is not None and parameter_filename:
        ascii_file = os.path.join(output_dir, parameter_filename)
        param_str = '%s, ' % sample_id + ', '.join('%.6g' % p for p in parameters) + '\n'
        with open(ascii_file, 'a') as f:
            f.write(param_str)


# -----------------------------------------------------------------
#  Fixed y-axis limits, shared by the inference plots and
#  plot_profile_single_new, so every profile figure in the papers uses
#  the same ranges.
# -----------------------------------------------------------------
def get_profile_ylims(profile_type):
    if profile_type in ('H', 'He_II', 'He_III'):
        return (-6, 0.5)
    elif profile_type == 'T':
        return (0, 10)
    return None


# -----------------------------------------------------------------
#  Plot Inference profiles generated using inference.py
# -----------------------------------------------------------------
def plot_inference_profiles(profiles, profile_type, parameters, output_dir='./',
                            labels=('Simulation', 'MLP', 'CVAE', 'CGAN', 'LSTM', 'CMLP', 'CLSTM'),
                            file_type='pdf', prefix=None):
    
    # default font size for the plot    
    font_size_title = 26
    font_size_ticks = 26
    font_size_legends = 22
    font_size_x_y = 30
    colors = {'Simulation': '#000000',
              'MLP': '#D81B60',
              'CVAE': '#0072B2',
              'CGAN': '#F0E442',
              'LSTM': '#19D4A1',
              'CMLP': '#E69F00',
              'CLSTM': '#64D500'}

    fig, ax = plt.subplots(figsize=(11, 8))

    # Fixed range per profile type. The parameters are no longer written into
    # the figure; they belong in the caption or in the appendix table.
    ylims = get_profile_ylims(profile_type)
    if ylims is not None:
        ax.set_ylim(ylims)

    def get_label_Y(profile_type):
        if profile_type == 'H':
            return r'$\log_{10}(x_{H_{II}}) $'
        elif profile_type == 'T':
            return r'$\log_{10}(T_{\mathrm{kin}}/\mathrm{K}) $'
        elif profile_type == 'He_II':
            return r'$\log_{10}(x_{He_{II}}) $'
        elif profile_type == 'He_III':
            return r'$\log_{10}(x_{He_{III}}) $'
        else:
            return r'Physical Unit'

    # convert inputs to usable forms
    if len(profiles.shape) != 2:
        profiles = profiles[np.newaxis, :]

    print('Producing Inference profile plot:')

    rc('font', family='serif')
    rc('text', usetex=True)

    ax.set_xlabel(r'Radius $\mathrm{[kpc]}$', fontsize=font_size_x_y, labelpad=10)
    ax.set_ylabel(get_label_Y(profile_type), fontsize=font_size_x_y, labelpad=10)

    ax.minorticks_on()
    ax.tick_params(axis='both', which='both', right=True, top=True, labelsize=font_size_ticks)

    ax.grid(which='major', color='#999999', linestyle='-', linewidth='0.4', alpha=0.4)
    for i in range(len(labels)):
        if labels[i] in colors.keys():
            ax.plot(profiles[i], c=colors[labels[i]], label=labels[i])
        else:
            color = "#"+''.join([random.choice('0123456789ABCDEF') for j in range(6)])
            ax.plot(profiles[i], c=color, label=labels[i])
            
    ax.legend(loc='best', frameon=False, prop={'size': font_size_legends})
    if prefix is None:
        timestamp = utils_get_current_timestamp()
        path = os.path.join(output_dir, '%s_inference_profile_%s.%s' % (profile_type, timestamp, file_type))
    else:
        path = os.path.join(output_dir, '%s_inference_profile_%s.%s' % (profile_type, prefix, file_type))

    fig.savefig(path)
    print('Saved plot to:\t%s' % path)


# -----------------------------------------------------------------
#  Plot Inference profiles generated using inference.py
# -----------------------------------------------------------------
def plot_inference_time_evolution(profiles, profile_type, parameters, output_dir='./',
                                  labels=('Simulation', 'MLP', 'CVAE', 'CGAN', 'LSTM', 'CMLP', 'CLSTM'),
                                  file_type='pdf', prefix=None):
    def get_label_Y(profile_type):
        if profile_type == 'H':
            return r'$\log_{10}(x_{H_{II}}) $'
        elif profile_type == 'T':
            return r'$\log_{10}(T_{\mathrm{kin}}/\mathrm{K}) $'
        elif profile_type == 'He_II':
            return r'$\log_{10}(x_{He_{II}}) $'
        elif profile_type == 'He_III':
            return r'$\log_{10}(x_{He_{III}}) $'
        else:
            return r'Physical Unit'

    # default font size for the plot
    font_size_title = 26
    font_size_ticks = 26
    font_size_legends = 22
    font_size_x_y = 32
    colors = {'Simulation': '#00000080',
              'MLP': '#D81B60',
              'CVAE': '#0072B2',
              'CGAN': '#F0E442',
              'LSTM': '#19D4A1',
              'CMLP': '#E69F00',
              'CLSTM': '#64D500'}

    is_simulation_known = 'Simulation' in labels
    if is_simulation_known:
        start = 1
        num_plots = len(labels) - 1
    else:
        start = 0
        num_plots = len(labels)

    # compute size of grid ie. rows and columns to fit all the plots
    columns = 2
    rows = int(np.ceil(num_plots / columns))

    # -----------------------------------------------------------------
    # figure setup
    # -----------------------------------------------------------------
    fig, ax = plt.subplots(nrows=rows, ncols=columns, sharex=True, sharey=True, figsize=(11, 11))
    plt.subplots_adjust(wspace=0, hspace=0)

    print('Producing Inference time evolution plot:')

    # Fixed range per profile type. The parameters are no longer written into
    # the figure; they belong in the caption or in the appendix table.
    ylims = get_profile_ylims(profile_type)
    if ylims is not None:
        ax[0][0].set_ylim(ylims)

    rc('font', family='serif')
    rc('text', usetex=True)

    for r, row in enumerate(ax):
        for c, ax0 in enumerate(row):
            ax0.plot([], c=colors[labels[start]], label=labels[start])
            ax0.plot([], c=colors[labels[0]], label=labels[0])

            for i in range(np.shape(profiles)[0]):

                if labels[start] in colors.keys():
                    ax0.plot(profiles[i][start], c=colors[labels[start]])
                else:
                    color = "#" + ''.join([random.choice('0123456789ABCDEF') for j in range(6)])
                    ax0.plot(profiles[i][start], c=colors[labels[start]])

                if is_simulation_known:
                    ax0.plot(profiles[i][0], c=colors[labels[0]])

            start += 1
            ax0.minorticks_on()
            ax0.tick_params(axis='both', which='both', right=True, top=True, labelsize=font_size_ticks)
            ax0.legend(loc='best', frameon=False, prop={'size': font_size_legends})
            ax0.grid(which='major', color='#999999', linestyle='-', linewidth='0.4', alpha=0.4)

    fig.text(0.5, 0.04, r'Radius $\mathrm{[kpc]}$', ha='center', fontsize=font_size_x_y)
    fig.text(0.02, 0.5, get_label_Y(profile_type), va='center', rotation='vertical', fontsize=font_size_x_y)

    if prefix is None:
        timestamp = utils_get_current_timestamp()
        path = os.path.join(output_dir, '%s_inference_profile_%s.%s' % (profile_type, timestamp, file_type))
    else:
        path = os.path.join(output_dir, '%s_inference_profile_%s.%s' % (profile_type, prefix, file_type))

    fig.savefig(path)
    print('Saved plot to:\t%s' % path)


# -----------------------------------------------------------------
#  visualise errors (truth vs inference) for whole parameter space
# -----------------------------------------------------------------
def plot_parameter_space_mse(parameters, profiles_true, profiles_gen, profile_type,
                             n_epoch, output_dir='./', prefix='test', file_type='png'):

    print('Making parameter-MSE plot: {} set, {} profiles, {} epochs'.format(prefix, profile_type, n_epoch))

    # -----------------------------------------------------------------
    # set up parameters labels
    # -----------------------------------------------------------------
    n_profiles = np.shape(parameters)[0]
    n_parameters = np.shape(parameters)[1]
    N = n_parameters

    # copy: these module-level lists must not be mutated, a second call in the
    # same process would otherwise wrap the names in '$' twice
    if N == 5:
        p_labels = list(p5_names_latex)
    else:
        p_labels = list(p8_names_latex)

    p_labels = ['$' + label + '$' for label in p_labels]

    # -----------------------------------------------------------------
    # add padding to limits
    # -----------------------------------------------------------------
    # parameter intervals (with some padding)

    padding_5 = [(7.5, 15.5), (5.5, 13.5), (0.5, 21.2), (0.94, 2.07), (-0.075, 1.075)]

    padding_8 = [(8.0 - 0.2, 15.0 + 0.2),
                 (6.0 - 0.39, 13.0 + 0.2),
                 (0.1 + 0.2, 21.0 + 0.1),
                 (0.0 - 0.14, 2.0 + 0.09),
                 (0.0 - 0.09, 1.0 + 0.09),
                 (0.0 - 0.09, 1.0 + 0.09),
                 (0.0 - 0.14, 2.0 + 0.09),
                 (0.6989700043360189 - 0.09, 2.6989700043360187 + 0.09)]

    if N == 5:
        padding = padding_5
    else:
        padding = padding_8

    # -----------------------------------------------------------------
    #  compute MSE for each sample
    # -----------------------------------------------------------------
    if profile_type == 'C':
        mse_array = (np.square((profiles_true) - (profiles_gen))).mean(axis=(2, 1))
    else:
        mse_array = (np.square((profiles_true) - (profiles_gen))).mean(axis=1)

    # mse_array = (np.square( 10**(profiles_true) - 10**(profiles_gen))).mean(axis=1)
    mse_array = np.log10(mse_array + 1e-11)

    # -----------------------------------------------------------------
    # set marker size
    # -----------------------------------------------------------------
    if N == 5:
        marker_size = 150
    else:
        marker_size = 15

    tick_label_size = 11
    label_size = 18

    # -----------------------------------------------------------------
    # set up main plot
    # -----------------------------------------------------------------
    f, ax_array = plt.subplots(N - 1, N - 1, figsize=(12, 12))
    for i in range(0, N - 1):
        for j in range(1, N):
            if j > i:

                ax = ax_array[N - 2 - i, j - 1].scatter(x=parameters[:, j],
                                                        y=parameters[:, i],
                                                        c=mse_array[:],
                                                        marker='h',
                                                        s=marker_size,
                                                        alpha=0.75,
                                                        edgecolors='none',
                                                        cmap=mpl.cm.inferno_r
                                                        )

                ax_array[N - 2 - i, j - 1].set_ylim(padding[i])
                ax_array[N - 2 - i, j - 1].set_xlim(padding[j])

                if i == 0:
                    # bottom row
                    ax_array[N - 2 - i, j - 1].tick_params(axis='x', which='major', labelsize=tick_label_size)
                    ax_array[N - 2 - i, j - 1].set_xlabel(xlabel=r'$\textrm{%s}$' % p_labels[j], size=label_size, labelpad=10)

                    if i != j - 1:
                        # turn of labels and ticks all panels except the leftmost panel
                        ax_array[N - 2 - i, j - 1].tick_params(axis='y', which='both', length=0.)
                        ax_array[N - 2 - i, j - 1].axes.yaxis.set_ticklabels([])

                if i == j - 1:
                    # leftmost panel in each row
                    ax_array[N - 2 - i, j - 1].tick_params(axis='y', which='major', labelsize=tick_label_size)
                    ax_array[N - 2 - i, j - 1].set_ylabel(ylabel=r'$\textrm{%s}$' % p_labels[i], size=label_size, labelpad=10)

                if (i != 0) and (i != j - 1):
                    # turn of labels & ticks for all panels not in the bottom row and not leftmost
                    ax_array[N - 2 - i, j - 1].tick_params(axis='y', which='both', length=0.)
                    ax_array[N - 2 - i, j - 1].axes.yaxis.set_ticklabels([])

                ax_array[N - 2 - i, j - 1].set_aspect('auto')

            else:
                # do not draw the panels above the diagonal
                ax_array[N - 2 - i, j - 1].axis('off')

    # -----------------------------------------------------------------
    # add color bar &  minor adjustments
    # -----------------------------------------------------------------
    cax = f.add_axes((0.07, 0.93, 0.5, 0.03), frameon=True, xticks=[], yticks=[])
    c_bar = f.colorbar(ax, cax, orientation='horizontal')
    c_bar.set_label(
        label=r'$\textrm{log}_{10} (\textrm{MSE of true and inferred profiles})$',
        weight='bold',
        size=20,
        labelpad=20
    )
    c_bar.ax.tick_params(labelsize=17)

    # make good use of space
    f.subplots_adjust(hspace=0, wspace=0, left=0.07, bottom=0.07, right=0.95, top=0.98)

    # -----------------------------------------------------------------
    # build file name & save file
    # -----------------------------------------------------------------
    if prefix:
        file_name = '%s_%s_parameter_space_MSE_%d_epochs.%s' % (profile_type, prefix, n_epoch, file_type)
    else:
        file_name = '%s_parameter_space_MSE_%d_epochs.%s' % (profile_type, n_epoch, file_type)

    output_file = osp.join(output_dir, file_name)
    f.savefig(output_file)

    print('\tSaved plot to: {} '.format(output_file))


# -----------------------------------------------------------------
#  visualise error distribution: histogram and density plot
# -----------------------------------------------------------------
def plot_error_density_mse(profiles_true, profiles_gen,
                           n_epoch, config, output_dir='./', profile_order=('H', 'T', 'He_II', 'He_III'),
                           prefix='test', file_type='pdf', add_title=True):

    print('Making frequency density plot: {} set, {} profiles, {} epochs'.format(prefix, config.profile_type, n_epoch))

    profile_type_to_color = {'H': 'steelblue',
                             'T': 'darkorange',
                             'He_II': 'darkgreen',
                             'He_III': 'darkgreen'
                            }

    # -----------------------------------------------------------------
    #  compute MSE for each sample
    # -----------------------------------------------------------------
    if len(np.shape(profiles_true)) == 2:
        profiles_true = profiles_true[:, np.newaxis, :]
        profiles_gen = profiles_gen[:, np.newaxis, :]
    
    mse_array = (np.square((profiles_true) - (profiles_gen))).mean(axis=2)
    mse_array = np.log10(mse_array + 1e-11)

    for i in range(np.shape(profiles_true)[1]):

        # -----------------------------------------------------------------
        #  set up figure
        # -----------------------------------------------------------------
        f, ax = plt.subplots(figsize=(6, 6))
        rc('font', family='serif')
        rc('text', usetex=True)
        
        if config.profile_type == 'C':
            hist_color = profile_type_to_color[profile_order[i]]
        else:
            hist_color = profile_type_to_color[config.profile_type]

        sns.histplot(mse_array[:, i], kde=True, bins=50, color=hist_color, alpha=0.25, ax=ax, stat='density',
                     edgecolor=None, legend=False
                     )

        ax.set_xlabel(r'$\textrm{log}_{10} (\textrm{MSE of true and inferred profiles})$', fontsize=25, labelpad=10)
        ax.set_ylabel(r'$\textrm{Frequency density}$', fontsize=25, labelpad=10)

        ax.tick_params(axis='y', which='major', labelsize=15)
        ax.tick_params(axis='x', which='major', labelsize=15)

        ax.minorticks_on()
        ax.yaxis.set_ticks_position('both')
        ax.xaxis.set_ticks_position('both')

        ax.grid(which='major', color='#999999', linestyle='-', linewidth='0.4', alpha=0.25)

        f.subplots_adjust(bottom=0.2, left=0.15)

        
        if config.profile_type == 'C':
            profile_prefix = profile_order[i]
        else:
            profile_prefix = config.profile_type

        if add_title:
            title_string = "%s -- %s -- %s" % (config.model, config.loss_type, profile_prefix.replace('_', r'\_'))
            f.suptitle(title_string, fontsize=25, y=0.95)

        path = os.path.join(output_dir, '%s_frequency_density_mse_%d_epochs.%s' % (profile_prefix, n_epoch, file_type))

        f.savefig(path)
        print('Saved plot to:\t%s' % path)
    plt.close('all')






# -----------------------------------------------------------------
#  Combined inference test runs (paper 1, Table 4)
#
#  Replaces the two separate figures produced by
#  paper_data/MLP1_inference_paper1/create_comparison_plot.py, putting all four
#  runs of Table 4 into one figure. Two layouts:
#
#    '2x2'  rows are the quantity, columns are the run group, so each column
#           keeps its own radial range and run (4) is not squashed.
#    '4x1'  four stacked panels on one radial range, panels butted together.
#           This is the layout originally requested; it costs run (4) about
#           half of the width its five snapshots occupy in the 2x2.
#
#  Style follows plot_profile_single_new(): ground truth in green drawn thick,
#  inference in orange drawn thinner on top, so agreement reads as an orange
#  line with a green fringe.
# -----------------------------------------------------------------

# radial and vertical ranges, as in the published figures
TEST_RUN_XLIM_123 = (-15, 1250)
TEST_RUN_XLIM_4 = (-5, 312)
TEST_RUN_YLIM_H123 = (-7.0, 0.2)
TEST_RUN_YLIM_T123 = (0.0, 10.5)
TEST_RUN_YLIM_H4 = (-5.5, 0.1)
TEST_RUN_YLIM_T4 = (1.5, 7.0)

# run identifiers, in axes fractions, carried over from the published figures
TEST_RUN_LABELS_H = {3: (0.088, 0.245), 1: (0.135, 0.56), 2: (0.655, 0.87)}
TEST_RUN_LABELS_T = {3: (0.088, 0.115), 1: (0.230, 0.26), 2: (0.545, 0.55)}


def _test_run_panel(ax, sim, inf, lw_gt, lw_inf, font_size_ticks):
    """Draw one panel: every ground-truth profile, then every inferred one."""
    epsilon = 1e-23
    for i in range(sim.shape[0]):
        ax.plot(np.log10(sim[i] + epsilon), color='green', linewidth=lw_gt,
                label='Ground truth' if i == 0 else None, zorder=2)
        ax.plot(inf[i], color='orange', linewidth=lw_inf,
                label='Inference' if i == 0 else None, zorder=3)
    ax.tick_params(axis='both', which='both', right=True, top=True,
                   direction='in', labelsize=font_size_ticks)
    ax.grid(which='major', color='#999999', linestyle='-', linewidth='0.4', alpha=0.4)
    ax.minorticks_on()


def plot_inference_test_runs(sim_123_H, inf_123_H, sim_123_T, inf_123_T,
                             sim_4_H, inf_4_H, sim_4_T, inf_4_T,
                             output_dir='./',
                             layout='2x2',
                             width=3.54,
                             aspect=1.05,
                             font_size=6.5,
                             line_width=0.8,
                             file_type='pdf'):
    """
    Combined comparison figure for the inference test runs of paper 1, Table 4.

    sim_* are STARDUST profiles in linear units, inf_* are the network outputs,
    already log10. The *_123 arrays hold runs (1), (2) and (3) at a fixed source
    age; the *_4 arrays hold the five snapshots of run (4).

    width is the final figure width in inches: 3.54 for one column, 7.2 for two.
    Type and rules are absolute, so include the figure at its natural size
    rather than scaling it with \\includegraphics.
    """
    from matplotlib.ticker import MultipleLocator

    print('Producing combined inference test run plot (%s):' % layout)

    rc('font', family='serif')
    rc('text', usetex=True)

    y_label_H = r'$\log_{10}(x_{\mathrm{H\,II}})$'
    y_label_T = r'$\log_{10}(T_{\mathrm{kin}}/\mathrm{K})$'
    x_label = r'Radius $[\mathrm{kpc}]$'

    fs_tick, fs_ann = font_size - 1.0, font_size - 0.5
    lw_gt, lw_inf = line_width, line_width * 0.72
    unit = width / 3.54

    if layout == '2x2':
        panel_w = (width - 0.95 * unit) / 2.0
        fig_h = 2 * panel_w / aspect + 0.75 * unit
        fig, ax = plt.subplots(2, 2, figsize=(width, fig_h))
        (ax_H123, ax_H4), (ax_T123, ax_T4) = ax
        fig.subplots_adjust(left=0.135, right=0.985, top=0.975, bottom=0.115,
                            wspace=0.245, hspace=0.10)
    else:
        panel_h = width / aspect
        fig_h = 4 * panel_h + 0.9 * unit
        fig, axes = plt.subplots(4, 1, figsize=(width, fig_h))
        ax_H123, ax_H4, ax_T123, ax_T4 = axes
        fig.subplots_adjust(left=0.165, right=0.975, top=0.985, bottom=0.075,
                            hspace=0.0)

    _test_run_panel(ax_H123, sim_123_H, inf_123_H, lw_gt, lw_inf, fs_tick)
    _test_run_panel(ax_H4, sim_4_H, inf_4_H, lw_gt, lw_inf, fs_tick)
    _test_run_panel(ax_T123, sim_123_T, inf_123_T, lw_gt, lw_inf, fs_tick)
    _test_run_panel(ax_T4, sim_4_T, inf_4_T, lw_gt, lw_inf, fs_tick)

    ax_H123.set_xlim(*TEST_RUN_XLIM_123); ax_H123.set_ylim(*TEST_RUN_YLIM_H123)
    ax_T123.set_xlim(*TEST_RUN_XLIM_123); ax_T123.set_ylim(*TEST_RUN_YLIM_T123)
    ax_H123.set_ylabel(y_label_H, fontsize=font_size)
    ax_T123.set_ylabel(y_label_T, fontsize=font_size)

    # the stacked layout has to share one radial range; the 2x2 does not
    xlim_4 = TEST_RUN_XLIM_123 if layout == '4x1' else TEST_RUN_XLIM_4
    ax_H4.set_xlim(*xlim_4); ax_H4.set_ylim(*TEST_RUN_YLIM_H4)
    ax_T4.set_xlim(*xlim_4); ax_T4.set_ylim(*TEST_RUN_YLIM_T4)

    if layout == '4x1':
        ax_H4.set_ylabel(y_label_H, fontsize=font_size)
        ax_T4.set_ylabel(y_label_T, fontsize=font_size)
        ax_T4.set_xlabel(x_label, fontsize=font_size, labelpad=2)
        for axx in (ax_H123, ax_H4, ax_T123):
            axx.tick_params(labelbottom=False)
        # panels touch, so prune the tick that would meet the panel above
        for axx, step in ((ax_H123, 2.0), (ax_H4, 2.0), (ax_T123, 2.0), (ax_T4, 1.0)):
            axx.yaxis.set_major_locator(MultipleLocator(step))
        for axx in (ax_H4, ax_T123, ax_T4):
            keep = [t for t in axx.get_yticks() if axx.get_ylim()[0] < t < axx.get_ylim()[1]]
            axx.set_yticks(keep[:-1] if keep else keep)
    else:
        for axx in (ax_T123, ax_T4):
            axx.set_xlabel(x_label, fontsize=font_size, labelpad=2)
        for axx in (ax_H123, ax_H4):
            axx.tick_params(labelbottom=False)
        for axx in (ax_H4, ax_T4):
            axx.xaxis.set_major_locator(MultipleLocator(100))

    for run, (fx, fy) in TEST_RUN_LABELS_H.items():
        ax_H123.text(fx, fy, r'\textbf{(%d)}' % run, transform=ax_H123.transAxes,
                     fontsize=fs_ann)
    for run, (fx, fy) in TEST_RUN_LABELS_T.items():
        ax_T123.text(fx, fy, r'\textbf{(%d)}' % run, transform=ax_T123.transAxes,
                     fontsize=fs_ann)

    # run (4) markers, in data coordinates so they stay with the curves
    if layout == '4x1':
        ax_H4.text(150, -1.35, r'\textbf{(4)}', fontsize=fs_ann, va='center')
        ax_T4.text(150, 5.40, r'\textbf{(4)}', fontsize=fs_ann, va='center')
        # the time range applies to all five curves, so it sits in the corner
        # rather than being attached to the bundle
        for axx in (ax_H4, ax_T4):
            axx.text(0.978, 0.90, r'$t=4\!\to\!20\,$Myr', transform=axx.transAxes,
                     fontsize=fs_ann + 0.8, ha='right', va='top')
        legend_loc = 'lower right'
    else:
        ax_H4.text(140, -1.15, r'\textbf{(4)}', fontsize=fs_ann, va='center')
        ax_H4.text(12, -4.78, r'$t=4\!\to\!20\,$Myr', fontsize=fs_ann - 0.5, va='center')
        ax_T4.text(40, 5.5, r'\textbf{(4)}', fontsize=fs_ann, va='center')
        legend_loc = 'upper right'

    handles, labels = ax_H123.get_legend_handles_labels()
    legend = ax_T4.legend(handles, labels, fontsize=fs_ann, loc=legend_loc,
                          frameon=True, handlelength=1.6, borderaxespad=0.4,
                          borderpad=0.4, labelspacing=0.3)
    legend.get_frame().set_linewidth(0.4)
    legend.get_frame().set_edgecolor('#333333')

    path = osp.join(output_dir, 'inference_test_runs_%s.%s' % (layout, file_type))
    fig.savefig(path)
    plt.close(fig)
    print('  Saved plot to:\t%s' % path)
