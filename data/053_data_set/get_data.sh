#!/bin/sh

# The training data exceed GitHub's 100 MB file size limit and are archived on
# Zenodo instead. This script downloads the five arrays of the 053 data set
# into the current directory and verifies their checksums.
#
#   cd data/053_data_set && sh ./get_data.sh
#
# TODO before release: set ZENODO_RECORD to the numeric id of the published
# Zenodo record (the last part of its DOI, 10.5281/zenodo.<id>).

ZENODO_RECORD="${ZENODO_RECORD:-TO_BE_INSERTED}"
BASEURL="https://zenodo.org/records/${ZENODO_RECORD}/files/"

# file name : md5 checksum
FILES="
data_HII_profiles.npy:62375d3a72ee14f12e1d96a589d3c1de
data_T_profiles.npy:bfbfbb279b41aed19c39d933633a67e3
data_parameters.npy:a8e1de335d896a7fcd573d401836a23e
data_HeII_profiles.npy:2c2bd60cbd837aaa42a9391d4c1d1a10
data_HeIII_profiles.npy:0ed606f9bc78e175583372ae203c0cbc
"

if [ "$ZENODO_RECORD" = "TO_BE_INSERTED" ]; then
    echo "Error: no Zenodo record id set. Edit ZENODO_RECORD at the top of this"
    echo "script, or run:  ZENODO_RECORD=<id> sh ./get_data.sh"
    exit 1
fi

if ! command -v wget > /dev/null 2>&1; then
    echo "Error: wget could not be found. Exiting"
    exit 1
fi

# md5sum on Linux, md5 on macOS
if command -v md5sum > /dev/null 2>&1; then
    md5_of() { md5sum "$1" | awk '{print $1}'; }
elif command -v md5 > /dev/null 2>&1; then
    md5_of() { md5 -q "$1"; }
else
    md5_of() { echo ""; }
    echo "Warning: neither md5sum nor md5 found. Can't verify file integrity"
fi

STATUS=0
for ENTRY in $FILES; do
    FILE=${ENTRY%%:*}
    CHECKSUM=${ENTRY##*:}

    wget -c -O "$FILE" "${BASEURL}${FILE}?download=1" || { echo "Download FAILED: $FILE"; STATUS=1; continue; }

    SUM=$(md5_of "$FILE")
    if [ -z "$SUM" ]; then
        :
    elif [ "$SUM" = "$CHECKSUM" ]; then
        echo "Checksum OK: $FILE"
    else
        echo "Checksum NOT ok: $FILE"
        STATUS=1
    fi
done

exit $STATUS
