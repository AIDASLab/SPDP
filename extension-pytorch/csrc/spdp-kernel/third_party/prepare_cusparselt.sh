#!/bin/bash
# Create download directory
mkdir -p ${SPDP_KERNEL_HOME}/third_party/cusparselt

# Download cuSparseLt
echo "Downloading cuSparseLt..."
wget -4 https://developer.download.nvidia.com/compute/cusparselt/redist/libcusparse_lt/linux-x86_64/libcusparse_lt-linux-x86_64-0.5.0.1-archive.tar.xz -P ${SPDP_KERNEL_HOME}/third_party/cusparselt

# Extract the archive
echo "Extracting cuSparseLt..."
cd ${SPDP_KERNEL_HOME}/third_party/cusparselt
tar -xf libcusparse_lt-linux-x86_64-0.5.0.1-archive.tar.xz --strip-components=1

# Remove the downloaded archive
rm libcusparse_lt-linux-x86_64-0.5.0.1-archive.tar.xz
