# vid

[![Go Reference](https://pkg.go.dev/badge/github.com/notnil/vid.svg)](https://pkg.go.dev/github.com/notnil/vid)
[![test](https://github.com/notnil/vid/actions/workflows/test.yml/badge.svg)](https://github.com/notnil/vid/actions/workflows/test.yml)

Video encoders, decoders and containers for Go, in pure Go: no cgo and no
dependencies outside the standard library.

| Package | Reads | Writes | Not supported |
|---|---|---|---|
| `h264` | Baseline to High 4:4:4 Predictive, 8 to 14 bits, interlaced, lossless | High profile, 4:2:0, 8 bits, progressive | reading SP and SI slices, separate color planes, scalable and multiview layers |
| `h265` | Main, Main 10 and the range extensions: 8 to 16 bits, all chroma formats, lossless | Main profile, 4:2:0, 8 bits | separate color planes, screen content coding, scalable and multiview layers |
| `vp8` | all of it | profile 0 | |
| `vp9` | all profiles: 8 to 12 bits, all chroma formats | profile 0: 4:2:0, 8 bits | |
| `av1` | all profiles: 8 to 12 bits, all chroma formats, film grain, scaled references | main profile: 4:2:0, 8 bits | large scale tiles, a choice of the operating point of scalable streams |
| `mp4` | MP4 and QuickTime, plain and fragmented | plain and fragmented | encryption, edit lists beyond the first edit |
| `webm` | WebM and Matroska | WebM and Matroska, also to a stream | encryption, compressed tracks |
| `mpegts` | H.264, H.265, AAC and MP3 in transport streams, also `.m2ts` | | other codecs, encryption, all but the first program |
| `hls` | on demand and live; transport streams, fragmented MP4, raw audio; AES-128 | on demand, live and low-latency, several qualities, separate audio, fragmented MP4, also for MPEG-DASH | changing the quality while reading, low-latency HLS as a reader, SAMPLE-AES, subtitles |
| `ivf` | the format of codec test streams | the same | |
| `y4m` | 8 to 16 bits, all chroma formats | the same | interlacing flags are only passed on |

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

The encoders of `h265`, `vp8`, `vp9` and `av1` take the same options, and `webm.NewWriter`
is like that of `mp4`. Then pass each frame to `enc.Encode`
and write the packets that it returns. At the end, do the same with those of
`enc.Flush`, and close the writer. The [example](example_test.go) has all of it.

`mp4.NewWriter` puts the index at the end of the file. For video on the web, use
`mp4.NewFastStartWriter`: the index comes first, so that a player can start
before it has the whole file. `mp4.NewFragmentedWriter` is for output that is
played while it is written, or that cannot seek.

- `Quality` is a constant rate factor. It goes from 1 to 51 for H.264, where the
  default is 23, and H.265, where it is 28. It goes from 1 to 63 for VP8, with
  the default 30, VP9, with 32, and AV1, with 32.
- `Bitrate` aims for an average size instead.
- `Effort` goes from 1, the fastest, to 9, the smallest files. The default is 5.
- `LowLatency` returns the packet of each frame at once, for live video.

The output does not depend on the number of CPUs.

## Stream

Package `hls` splits video into the segments and playlists of HTTP Live Streaming. Each stream is
a track: the same video in several sizes, for players to choose from, and audio.

```go
w, err := hls.NewWriter(hls.Dir("out"), nil,
	hls.Track{Name: "720p", Stream: large.Stream()},
	hls.Track{Name: "360p", Stream: small.Stream()},
	hls.Track{Name: "english", Stream: audio, Language: "en"})
```

Write the packets of the encoders to it, or those of a file, as in this
[example](hls/example_test.go). Then `http.Handle("/", hls.Handler(os.DirFS("out")))` serves it, and
`/main.m3u8` is what to play: in Safari as it is, and elsewhere with
[hls.js](https://github.com/video-dev/hls.js).

For live video, set `Live` in `hls.Options`. With a `Window` as well, old segments are deleted, and
`hls.Memory` keeps the files in memory and serves them.

Viewers are then about three segments behind. With `PartLength`, such as 200 ms, it is low-latency HLS:
segments are sent in parts, and `hls.Memory` holds the requests of players until the next part exists.

Set `DASH` to also write `/main.mpd`, for players of MPEG-DASH such as
[dash.js](https://github.com/Dash-Industry-Forum/dash.js) and
[Shaka Player](https://github.com/shaka-project/shaka-player). It lists the same segments.

Segments start with key frames. Set `Key` in the frame at the start of each segment,
such as every six seconds, in all encoders.

`hls.Open` reads a stream, from the web or from files, live or not. It is a `vid.Demuxer`, so its
packets can go to a decoder, or to an MP4 file as they are:

```go
r, err := hls.Open(ctx, "https://example.com/main.m3u8", nil)
```

Package `scale` makes the frames for the smaller sizes:

```go
w, h := scale.Fit(1920, 1080, 640, 360) // keeps the proportions
s, err := scale.New(scale.Options{Width: w, Height: h})
small, err := s.Scale(frame)
```

## Speed

[BENCHMARKS.md](BENCHMARKS.md) compares the codecs with the other pure Go
packages and with FFmpeg, x264, x265, vpxenc, aomenc and SVT-AV1, which are C and
assembly. In short:

Decoding H.264 is 1.9 to 3.0 times as fast as in the fastest of the other
packages. FFmpeg is 1.6 to 1.8 times as fast as this one on one CPU, and 0.8 to
1.3 times on four.

The H.264 encoder at its default effort is 10 times as fast as go.264, the
other pure Go encoder, on one CPU and 24 to 33 times on four, with smaller files.
Against x264 with the preset medium, its files are 2% smaller to 7% larger at
equal PSNR and up to 9% larger at equal SSIM, and it takes 1.0 to 1.7 times as
long.

Decoding H.265 is 3 to 6 times as fast as in gen2brain/h265. It is about as fast
as in FFmpeg on one CPU, at most 15% slower, and 1.1 to 1.5 times as fast on four.

The H.265 encoder at its default effort makes files that are 1% smaller to 16%
larger than those of x265 with the preset medium at equal PSNR, and 6% smaller to
13% larger at equal SSIM. It runs at 0.4 to 0.7 times the speed of x265. The other
pure Go encoder, gen2brain/h265, has key frames only, so its files are several
times as large on most video. With key frames only here as well, this one is
about 5 times as fast on one CPU; its files are up to 14% larger at equal PSNR and
13% to 16% smaller at equal SSIM.

Decoding VP8 is 9% to 15% faster than in gen2brain/vpx, which has assembly for it,
on one CPU, and up to 16% faster on four. FFmpeg is 1.1 to 1.3 times as fast on
one CPU, and 0.8 to 0.9 times on four.
Decoding VP9 is 1.6 to 2.2 times as fast as in that package on one CPU, and 2.5 to
3 times on four. At 10 bits it is 3 to 5 times as fast as in the other packages.
FFmpeg is 1.2 times as fast on one CPU and 1.6 times at 10 bits, but only 0.6 to
0.9 times on four.

The VP8 encoder at its default effort makes files that are up to 17% smaller than
those of vpxenc with cpu-used 1 at equal PSNR, and 28% smaller to 5% larger at
equal SSIM. It runs at 0.9 to 1.5 times the speed of vpxenc on one CPU.

The VP9 encoder at its default effort makes files that are 8% smaller to 7%
larger than those of vpxenc with cpu-used 1 at equal PSNR, and 13% smaller to 2%
larger at equal SSIM. It runs at 1.7 to 2.2 times the speed of vpxenc on one
CPU. The other encoder in Go, thesyncim/govpx, needs 1.5 times to several times
the bits.

Decoding AV1 is 1.3 times as fast as in gen2brain/gav1d on one CPU, and 1.6 to 2.9
times on four. At 10 bits it is 2 to 4 times as fast. FFmpeg, with dav1d, is 1.7 to
2.5 times as fast on one CPU, and 1.0 to 1.5 times on four.

The AV1 encoder at its default effort makes files that are 1% to 21% larger than
those of aomenc with cpu-used 6 at equal PSNR, and 14% smaller to 9% larger at
equal SSIM. It runs at 0.6 to 1.3 times the speed of aomenc. SVT-AV1 is still ahead:
its preset 5 is about as fast and makes smaller files, and its preset 8 is 4 to 7 times
as fast with files of about the same size on two of three clips. The other
encoder in Go, gen2brain/gav1d, has key frames only. With key frames only here as
well, files are 4% to 12% smaller than its files at equal PSNR and 9% to 20%
smaller at equal SSIM. It takes 1.6 to 2.1 times as long as gav1d on one CPU, and is 1.3
to 1.9 times as fast on four.

Scaling a frame from 1080 to 540 lines with the bicubic filter takes 1.2 ms on one CPU and 0.9 ms on
four. That is about 20 times as fast as in nfnt/resize and 70 times as fast as in x/image/draw,
which also converts to RGB. FFmpeg's swscale is 1.3 times as fast on one CPU and 1.6 times on four.

## Tests

- The decoder's output is identical to FFmpeg's for 225 of the 230 conformance
  streams of ITU-T H.264.1. Of the other five, three have slice groups (FMO),
  which FFmpeg does not decode, so that only their completeness is checked, and
  two have SP slices, which this package does not support.
- 190 conformance streams of H.265, version 1 and range extensions, decode to
  pictures with the hashes that are in the streams.
- The 61 test vectors of VP8 and 314 of VP9 decode to pictures with the
  checksums that come with them.
- 239 test vectors of AV1, and 76 streams made to use rare features, decode to the
  same pictures as in libdav1d.
- FFmpeg decodes what the encoders write to exactly the pictures that this
  library's decoders make of it.
- FFmpeg plays the output of `hls`. So does hls.js in Chromium, with changes between two sizes: H.264
  with AAC on demand and live, and VP9 and AV1 with Opus on demand.
- With segments of 2 s, live video in hls.js on the same machine is about 6 s behind the source,
  and about 1.1 s with parts of 200 ms. Shaka Player and FFmpeg play that stream too.
- FFmpeg reads the output for MPEG-DASH, and dash.js and Shaka Player play it in Chromium: H.264 with
  AAC, on demand and live.
- What `scale` makes with the Lanczos filter differs from the output of FFmpeg's swscale by rounding
  only, with a PSNR of 70 dB.
- `hls` reads streams that FFmpeg makes, with all frames and none damaged: transport streams, also
  encrypted or cut inside of frames, byte ranges, fragmented MP4 and separate audio.
- Every decoder and demuxer is fuzzed, and so are the encoders.

To run the conformance tests, set `H264_STREAMS` to a copy of
[these streams](https://github.com/traffaillac/h264-conformance-bitstreams), and
`H265_STREAMS` to a directory with the `.bit` and `.md5` files of
[these](https://github.com/kupix/bitstreams). `VP8_STREAMS` and `VP9_STREAMS` are
directories with the test vectors of libvpx and their `.md5` files, and
`AV1_STREAMS` is one with those of libaom.

## License

Apache 2.0; see [LICENSE](LICENSE), and [THIRD_PARTY](THIRD_PARTY) for tables that come
from other projects. H.264 and H.265 are covered by patents in some
countries, and this license does not include any rights to them.
