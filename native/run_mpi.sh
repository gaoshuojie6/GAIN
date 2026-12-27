#!/usr/bin/env bash
set -euo pipefail
native=$(cd "$(dirname "$0")" && pwd)
package=$(dirname "$native")
image=${DDSA_NATIVE_IMAGE:-gain-gmcore:0.1.0}
exec docker run --rm --cpus=4 --shm-size=1g --network=none \
  --user "$(id -u):$(id -g)" -e OMP_NUM_THREADS=1 \
  -v "$package:$package:ro" -v "$PWD:$PWD" -w "$PWD" \
  "$image" mpiexec "$@"
