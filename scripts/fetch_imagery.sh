#!/usr/bin/env bash
# Bring the imagery of some cities back to this machine (it is not in git: 13 GB).
#
#   scripts/fetch_imagery.sh sp rj                     # copy from the training machine (rsync over ssh)
#   SOURCE=download scripts/fetch_imagery.sh sp        # or download again from the map services (hours)
#
# Cities: sp rj vinhedo valinhos rio_preto sorocaba jundiai. TRAINING_HOST is the ssh name of
# the training machine, TRAINING_REPO the repository folder there. Both resume where they stopped.
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# -gt 0 ] || { sed -n 2,9p "$0"; exit 2; }
HOST=${TRAINING_HOST:-BeihangMachine}
REMOTE=${TRAINING_REPO:-tennis-courts-sao-paulo}
PY=.env/bin/python; [ -x "$PY" ] || PY=python3

for city in "$@"; do
    # the data folder of the city, as download_ortofotos.py defines it
    folder=$("$PY" -c "import sys; sys.path.insert(0, 'scripts'); import download_ortofotos as d; \
print(d.CITIES[sys.argv[1]]['out'].relative_to(d.REPO))" "$city")
    if [ "${SOURCE:-vm}" = download ]; then
        "$PY" scripts/download_ortofotos.py download --cidade "$city"
    else
        echo "$city: $HOST:$REMOTE/$folder/tiles -> $folder/tiles"
        mkdir -p "$folder"
        rsync -a "$HOST:$REMOTE/$folder/tiles" "$folder/"
    fi
done
