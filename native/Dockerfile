ARG BASE_IMAGE=ubuntu:22.04
FROM ${BASE_IMAGE}
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates cmake pkg-config make gfortran gcc g++ mpich libmpich-dev \
    libnetcdf-dev libnetcdff-dev libhdf5-dev liblapack-dev libblas-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /work
