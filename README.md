# vid

[![Go Reference](https://pkg.go.dev/badge/github.com/notnil/vid.svg)](https://pkg.go.dev/github.com/notnil/vid)
[![test](https://github.com/notnil/vid/actions/workflows/test.yml/badge.svg)](https://github.com/notnil/vid/actions/workflows/test.yml)

Video encoders, decoders and containers for Go, in pure Go: no cgo and no
dependencies outside the standard library.

| Package | Reads | Writes | Not supported |
|---|---|---|---|
| `h264` | Baseline to High 4:4:4 Predictive, 8 to 14 bits, interlaced, lossless | High profile, 4:2:0, 8 bits, progressive | reading SP and SI slices, separate color planes, scalable and multiview layers |
| `h265` | Main, Main 10 and the range extensions: 8 to 16 bits, all chroma formats, lossless | Main profile, 4:2:0, 8 bits | separate color planes, screen content coding, scalable and multiview layers |
| `mp4` | MP4 and QuickTime, plain and fragmented | plain and fragmented | encryption, edit lists beyond the first edit |
| `y4m` | 8 to 16 bits, all chroma formats | the same | interlacing flags are only passed on |

VP8, VP9, AV1 and WebM are planned.

## Install

```
go get github.com/notnil/vid
```

This needs Go 1.27 or later. Build with `GOEXPERIMENT=simd` for full speed on
x86-64 processors with AVX2. Everything else runs the plain Go code, as does the
build tag `nosimd`. The output is the same either way.

## Decode

Import the packages for the containers and codecs you want, and `vid.Open` finds
the right ones:

```go
import (
	"github.com/notnil/vid"
	_ "github.com/notnil/vid/h264"
	_ "github.com/notnil/vid/h265"
	_ "github.com/notnil/vid/mp4"
)

r, err := vid.Open(file)
if err != nil {
	return err
}
for {
	f, err := r.Next()
	if err == io.EOF {
		break
	}
	if err != nil {
		return err
	}
	show(f.Image, f.PTS) // f.Image is an image.Image
	f.Release()          // lets the decoder use the memory again
}
```

Frames are `*image.YCbCr`, `*image.Gray`, or `*vid.YCbCr16` for more than eight
bits. `Release` is optional, but without it every frame is new memory.

## Encode

```go
enc, err := h264.NewEncoder(h264.EncoderOptions{Width: 1280, Height: 720, RateNum: 30, RateDen: 1})
if err != nil {
	return err
}
out, err := mp4.NewWriter(file, enc.Stream())
```

`h265.NewEncoder` takes the same options. Then pass each frame to `enc.Encode`
and write the packets that it returns. At the end, do the same with those of
`enc.Flush`, and close the writer. The [example](example_test.go) has all of it.

- `Quality` is a constant rate factor from 1 to 51. The default is 23 for H.264
  and 28 for H.265.
- `Bitrate` aims for an average size instead.
- `Effort` goes from 1, the fastest, to 9, the smallest files. The default is 5.
- `LowLatency` returns the packet of each frame at once, for live video.

The output does not depend on the number of CPUs.

## Speed

[BENCHMARKS.md](BENCHMARKS.md) compares the codecs with the other pure Go
packages and with FFmpeg, x264 and x265. Decoding H.264 is 1.4 to 1.9 times as fast as
in the fastest of the other packages, and takes about twice as long as in FFmpeg,
which is C and assembly.

The H.264 encoder at its default effort is 8 to 10 times as fast as go.264, the
other pure Go encoder, on one CPU and 19 to 26 times on four, with smaller files.
Against x264 with the preset medium, its files are 2% to 17% larger at equal PSNR
and 3% to 20% larger at equal SSIM, and it takes 1.3 to 2.2 times as long.

Decoding H.265 is 2.5 to 3.5 times as fast as in gen2brain/h265. FFmpeg is at
most 1.6 times as fast as this package.

The H.265 encoder at its default effort makes files that are 4% smaller to 13%
larger than those of x265 with the preset medium at equal PSNR, and 7% smaller to
9% larger at equal SSIM. It runs at 0.5 to 0.9 times the speed of x265. The other
pure Go encoder, gen2brain/h265, has key frames only, so its files are several
times as large on most video. With key frames only here as well, this one is 3.6
to 3.9 times as fast on one CPU; its files are 7% to 16% larger at equal PSNR and
4% to 10% smaller at equal SSIM.

## Tests

- The decoder's output is identical to FFmpeg's for 225 of the 230 conformance
  streams of ITU-T H.264.1. Of the other five, three have slice groups (FMO),
  which FFmpeg does not decode, so that only their completeness is checked, and
  two have SP slices, which this package does not support.
- 190 conformance streams of H.265, version 1 and range extensions, decode to
  pictures with the hashes that are in the streams.
- FFmpeg decodes what the encoders write to exactly the pictures that this
  library's decoders make of it.
- Every decoder and demuxer is fuzzed, and so are the encoders.

To run the conformance tests, set `H264_STREAMS` to a copy of
[these streams](https://github.com/traffaillac/h264-conformance-bitstreams), and
`H265_STREAMS` to a directory with the `.bit` and `.md5` files of
[these](https://github.com/kupix/bitstreams).

## License

Apache 2.0; see [LICENSE](LICENSE), and [THIRD_PARTY](THIRD_PARTY) for tables that come
from other projects. H.264 and H.265 are covered by patents in some
countries, and this license does not include any rights to them.
