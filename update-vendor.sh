#!/usr/bin/env bash
set -euo pipefail

# This script will download pinned versions of the original C++ library
# into `vendor`. The pinned versions can be updated to pull in a more recent
# version of the library.
#
# `curl` is required.

# Pinned upstream versions.
STRETCH_VERSION="7c13c1dbbd8f80e523b4ef6f657ade7716832bd7"
LINEAR_VERSION="0.1.2"

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
vendor_dir="$repo_root/vendor"

fetch() {
	local url="$1"
	local dest="$2"

	echo "Downloading $url"
	curl --fail --silent --show-error --location "$url" --output "$dest"
}

mkdir -p "$vendor_dir/signalsmith-linear"

fetch "https://raw.githubusercontent.com/Signalsmith-Audio/signalsmith-stretch/$STRETCH_VERSION/signalsmith-stretch.h" \
	"$vendor_dir/signalsmith-stretch.h"
fetch "https://raw.githubusercontent.com/Signalsmith-Audio/linear/$LINEAR_VERSION/fft.h" \
	"$vendor_dir/signalsmith-linear/fft.h"
fetch "https://raw.githubusercontent.com/Signalsmith-Audio/linear/$LINEAR_VERSION/stft.h" \
	"$vendor_dir/signalsmith-linear/stft.h"
