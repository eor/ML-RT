# Data related to the papers

This directory contains the small data products, plot scripts and timing measurements behind the
two papers. Everything that exceeds GitHub's file size limit is archived on Zenodo
(DOI: *to be inserted*) and fetched by the scripts in this directory:

| Script | Fetches | Size |
|--------|---------|------|
| `pretrained_models.sh` | best model and configuration of every architecture | 0.4 GB |
| `production_runs.sh` | complete output of the training runs the papers quote | 2.3 GB |
| `MLP1_optimisation_runs.sh` | runs behind the loss function comparison of paper 1 | 1.0 GB |

Each script verifies the checksum of the download and unpacks it in place.
