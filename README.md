# ML-RT
ML-RT stands for Machine Learning and Radiative Transfer. It is a project aimed at examining the possibility of using 
machine learning techniques to emulate radiative transfer simulation results.



## Setup

### Software requirements

We assume your system is equipped with the following:

* Python 3.10 or newer
* bash, wget, unzip (`sudo apt install wget unzip` on Debian derivatives; usually present already)
* a working LaTeX installation — the plotting routines typeset labels with `usetex=True` and need
  `latex`, `dvipng` and the `type1cm` package on `PATH` (TeX Live on Linux, MacTeX on macOS).
  To opt out, set `mpl.rc('text', usetex=False)` at the top of `src/common/plot.py`.
* optionally an NVIDIA GPU; everything also runs on CPU, only slower

### Python dependencies

`requirements.txt` is the single source of truth for the Python dependencies. Pick whichever of
the following suits you — they all install the same set.

#### venv + pip

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

#### uv

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

#### conda / mamba

`environment.yml` deliberately contains no package list of its own; it provides the interpreter
and installs everything from `requirements.txt`, so the two setups cannot drift apart.

```bash
conda env create -f environment.yml
conda activate ml-rt
```

#### GPU builds of PyTorch

The default wheels are CPU-only on macOS and CUDA-enabled on Linux. For a specific CUDA version,
install `torch` first following the selector at <https://pytorch.org/get-started/locally/>, then
install the remaining requirements.

### Training data download

The training data exceed GitHub's file size limit and are archived on Zenodo (DOI: *to be inserted*).
The data set used throughout both papers is `053_data_set`:

```bash
cd ./data/053_data_set/
sh ./get_data.sh
```

The script downloads the parameter array and the four profile arrays (H II, He II, He III and
kinetic temperature; about 2.5 GB in total) and verifies their checksums.


## Training

Each architecture has its own training script in `src/`: `mlp.py`, `cvae.py`, `cgan.py`, `lstm.py`,
`cmlp.py` and `clstm.py`. For example, to train the baseline MLP on the hydrogen ionization
profiles with the settings of the production run used in the papers:

```bash
cd ./src/
python3 mlp.py --data_dir ../data/053_data_set --profile_type H \
    --n_epochs 2000 --batch_size 32 --lr 0.00015 --no-batch_norm --no-dropout --loss_type MSE
```

Every run creates a directory `output/run_<date>__<time>/` holding the configuration
(`config.dict`, and `log` in plain text), the best model and the test set predictions
(`data_products/`) and diagnostic plots (`plots/`). The split into training, validation and test
set is seeded, so it is the same for every run.

The run above takes about an hour on a single GPU. For a quick functional test set
`--n_epochs 2 --testing_interval 1`, which finishes in about a minute on a laptop CPU. All options
are listed by `--help`. The settings of every production run can be read from
`paper_data/production_runs/<run>/log` once the archive has been downloaded (see below).


## Running Inference
To run pretrained models with custom input, you will need to download the pretrained models first. To do this, 
navigate to the `paper_data` directory via `cd ./paper_data` and run the `pretrained_models.sh` script:
```bash
bash ./pretrained_models.sh
```
This script will download and extract all pretrained models. To run inference on them, navigate to the `src` folder, 
which contains the run scripts, including `inference.py`:
```bash
cd ./src/
python3 inference.py
```
By default, the script compares all six architectures with the four STARDUST test runs stored in
`paper_data/arch_comparison/SD_runs/`, which produces the inference figures of the second paper (a few
seconds on a laptop CPU). It can easily be adapted to 
run inference with custom parameters. Furthermore, one can select what models to use, measure inference time, and more.
The main function at the bottom of `inference.py` features a sample implementation. 

## Reproducing the paper figures and tables

Download the archived training runs first (`cd ./paper_data && bash ./production_runs.sh`, 2.3 GB).

**Profile comparison figures and appendix parameter tables (both papers)** are regenerated from
the runs in `paper_data/production_runs/` by:

```bash
cd ./etc/
python regenerate_paper_figures.py --dry-run   # show what would be produced
python regenerate_paper_figures.py             # write into ../paper_figures/
```

The script never writes into `paper_data/`; it stages each run in a temporary directory that
points at the real data products. The sample selection is hard-coded; the comments at the top of
the script explain why.

**The inference test runs of paper 1** (the four parameter sets of its Table 4, compared with the
corresponding STARDUST runs) are plotted by:

```bash
cd ./paper_data/MLP1_inference_paper1/
python create_comparison_plot.py                 # 2x2 layout, as in the paper
python create_comparison_plot.py --layout 4x1    # alternative stacked layout
```

**The loss function comparison of paper 1** is plotted by
`paper_data/MLP1_optimisation/optimisation_comparison.py`. It reads the loss curves of the
optimisation runs (`DTW_loss_H/`, `DTW_loss_T/`, `MSE_loss_H/`, `MSE_loss_T/`), which are too large
for this repository and are fetched by `bash ./MLP1_optimisation_runs.sh` in `paper_data/`; the
resulting figures are included here. **The inference figures of paper 2** are written by `python inference.py` in `src/` (see
above), and the sources of the architecture diagrams are in `diagrams/`.

**Timing.** The measurements behind the timing tables of both papers are stored in
`paper_data/timing/`, together with a short description of how they were taken. They were
produced by `etc/benchmark_epoch_times.py` (training time per epoch),
`etc/inference_batch_sweep.py` (inference throughput and memory) and
`etc/stardust_timing/run_stardust_timing.py` (cost of the radiative transfer code itself, which
requires a compiled copy of [STARDUST](https://github.com/eor/STARDUST)). The SLURM job files in
`etc/slurm/` and the container recipes in `apptainer/` show how these were run on a cluster;
partition and module names in them are site-specific.

## Cite this repo / work
tba.

## Feedback
Feedback and questions are welcome. Please get in touch.
