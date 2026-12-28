#!/bin/sh

# Download one of the archives that are too large for GitHub, verify its
# checksum and unpack it here. Used by pretrained_models.sh, production_runs.sh
# and MLP1_optimisation_runs.sh; not meant to be called directly.
#
#   get_archive.sh <file name> <md5 checksum> <Google Drive id or "-">
#
# The files are archived on Zenodo. Set ZENODO_RECORD below to the numeric id
# of the record (the last part of its DOI, 10.5281/zenodo.<id>). Until that is
# set the script falls back to the original Google Drive copy where one exists.

ZENODO_RECORD="${ZENODO_RECORD:-TO_BE_INSERTED}"

NAME=$1
CHECKSUM=$2
GDRIVE_ID=$3

if [ "$ZENODO_RECORD" != "TO_BE_INSERTED" ]; then
    if ! command -v wget > /dev/null 2>&1; then
        echo "Error: wget could not be found. Exiting"; exit 1
    fi
    wget -c -O "$NAME" "https://zenodo.org/records/${ZENODO_RECORD}/files/${NAME}?download=1" || exit 1
elif [ "$GDRIVE_ID" != "-" ]; then
    if ! command -v gdown > /dev/null 2>&1; then
        echo "Error: gdown could not be found. Exiting"; exit 1
    fi
    gdown "https://drive.google.com/uc?id=${GDRIVE_ID}" -O "$NAME" || exit 1
else
    echo "Error: no Zenodo record id set. Set ZENODO_RECORD in get_archive.sh,"
    echo "or prefix the command with ZENODO_RECORD=<id>."; exit 1
fi

# md5sum on Linux, md5 on macOS
if command -v md5sum > /dev/null 2>&1; then
    SUM=$(md5sum "$NAME" | awk '{print $1}')
elif command -v md5 > /dev/null 2>&1; then
    SUM=$(md5 -q "$NAME")
else
    SUM=""
    echo "Warning: neither md5sum nor md5 found. Can't verify file integrity"
fi

if [ -n "$SUM" ]; then
    if [ "$SUM" = "$CHECKSUM" ]; then
        echo "Checksum OK: $NAME"
    else
        echo "Checksum NOT ok: $NAME"; exit 1
    fi
fi

if ! command -v unzip > /dev/null 2>&1; then
    echo "Error: unzip could not be found. Exiting"; exit 1
fi
unzip -q -o "$NAME" && echo "Unpacked: $NAME"
