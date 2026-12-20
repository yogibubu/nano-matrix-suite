#!/bin/sh
# Install the libc++ used by the macOS ARM64 0.1.0rc9 wheels in a new directory.
set -eu

if [ "$#" -ne 1 ]; then
    printf 'Usage: %s NEW_DIRECTORY\n' "$0" >&2
    exit 2
fi
if [ "$(uname -s)" != Darwin ] || [ "$(uname -m)" != arm64 ]; then
    printf 'This runtime is for macOS ARM64.\n' >&2
    exit 2
fi

package=libcxx-22.1.8-h55c6f16_0
mkdir "$1"
cd "$1"
curl --fail --silent --show-error --location --retry 3 \
    "https://conda.anaconda.org/conda-forge/osx-arm64/$package.conda" \
    --output "$package.conda"
printf '%s  %s\n' a2e7abab5add9750fab064c024394de48e49f97631c605ad5db5c8ac3fc769ef "$package.conda" \
    | shasum -a 256 -c - >&2
unzip -p "$package.conda" "pkg-$package.tar.zst" > "$package.tar.zst"
tar -xf "$package.tar.zst" lib/libc++.1.dylib lib/libc++.1.0.dylib
test -f lib/libc++.1.dylib
printf '%s/lib\n' "$(pwd -P)"
