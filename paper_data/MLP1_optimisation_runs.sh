#!/bin/sh

# GitHub has a 100MB file size limit, so please download the data using this script.

# Runs behind the loss function comparison of paper 1 (unpacks into MLP1_optimisation/).
sh "$(dirname "$0")/get_archive.sh" MLP1_optimisation_runs.zip 59a2fd330fc9db6ace61de35c31f46b9 -
