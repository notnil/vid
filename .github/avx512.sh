#!/bin/sh
# Fails if the library contains AVX-512 instructions. Some simd/archsimd
# methods on 256-bit vectors compile to them, and they crash on processors that
# only have AVX2. Such an instruction starts with the byte 62.
set -e
export GOEXPERIMENT=simd GOARCH=amd64
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
for pkg in h264 h265 vp8 vp9 av1 internal/pel internal/look internal/fdct scale mp4 y4m; do
	out=$dir/$(basename "$pkg")
	go test -c -o "$out" "./$pkg"
	go tool objdump -s 'notnil/vid' "$out" >>"$dir/code"
done
awk '/^TEXT/ { fn = $2 }
	$1 ~ /\.go:/ && $3 ~ /^62/ && $4 != "?" { print fn, $1, $4 }' "$dir/code" | sort -u >"$dir/found"
cat "$dir/found"
test ! -s "$dir/found"
