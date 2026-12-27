#!/usr/bin/env bash
set -euo pipefail
native=$(cd "$(dirname "$0")" && pwd)
package=$(dirname "$native")
image=${DDSA_NATIVE_IMAGE:-gain-gmcore:0.1.0}
mkdir -p "$native/build"
docker build --build-arg "BASE_IMAGE=${DDSA_NATIVE_BASE_IMAGE:-ubuntu:22.04}" -t "$image" -f "$native/Dockerfile" "$native"
docker run --rm --cpus=4 --user "$(id -u):$(id -g)" \
  -v "$package/code/gmcore:/source:ro" -v "$native/build:/build" \
  "$image" bash -ec 'FC=mpif90 CC=mpicc cmake -S /source -B /build \
    -DCMAKE_Fortran_COMPILER=mpif90 -DCMAKE_C_COMPILER=mpicc \
    -DCMAKE_BUILD_TYPE=Release -DUSE_CAM=OFF -DUSE_CHEM=OFF -DUSE_CLM=OFF;
    cmake --build /build --target gmcore_driver.exe --parallel 4'
