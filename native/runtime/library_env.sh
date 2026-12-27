#!/usr/bin/env bash
# A locally built GMCORE normally uses its installed MPI/NetCDF libraries.
# Set GMCORE_LIBRARY_PATH only when those libraries are outside the loader path.
if [[ -n "${GMCORE_LIBRARY_PATH:-}" ]]; then
    export LD_LIBRARY_PATH="$GMCORE_LIBRARY_PATH${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
