# Benchmarks

Made by `bench/report.py` with go1.27.5 and `GOEXPERIMENT=simd` on 4 threads of a virtual machine (Intel(R) Xeon(R) Processor). FFmpeg and x264 are C and assembly and are here as a reference.

Losses are in **bold**: where another Go library, or x264 at the setting it is compared with, does better.

## H.264 decoding

Frames per second. Streams are from x264: High profile with CABAC and B frames, and `base` for the Baseline profile.

| Stream | CPUs | notnil/vid | gen2brain/h264 | oops1/go.264 | thesyncim/goh264 | FFmpeg |
|---|--:|--:|--:|--:|--:|--:|
| niklas | 1 | 168 | 104 | 86 | 103 | 380 |
| niklas | 4 | 471 | 260 | 88 | 102 | 800 |
| niklas-base | 1 | 212 | 111 | 124 | 96 | 508 |
| niklas-base | 4 | 729 | 376 | 127 | 94 | 1176 |
| crowd | 1 | 414 | 256 | 236 | 257 | 769 |
| crowd | 4 | 1027 | 625 | 241 | 256 | 1493 |
| sports1080 | 1 | 78 | 44 | 40 | 38 | 171 |
| sports1080 | 4 | 238 | 125 | 40 | 38 | 455 |

Memory for decoding a whole stream on 4 CPUs: megabytes allocated, and number of allocations.

| Stream | notnil/vid | gen2brain/h264 | oops1/go.264 | thesyncim/goh264 |
|---|--:|--:|--:|--:|
| niklas | **18 MB, 2532** | 31 MB, 753 | 166 MB, 11418 | 224 MB, 2210 |
| niklas-base | **17 MB, 1640** | 26 MB, 619 | 167 MB, 10948 | 226 MB, 2011 |
| crowd | **7 MB, 3837** | 8 MB, 1148 | 81 MB, 4783 | 106 MB, 3574 |
| sports1080 | **38 MB, 3512** | 69 MB, 1054 | 534 MB, 37358 | 744 MB, 3249 |

## H.264 encoding

How much larger files are than those of x264 with the preset medium, on average at equal quality (BD rate over the constant rate factors 20 to 35). x264 runs with `-tune ssim`. Less is better. go.264 runs with its defaults plus CABAC and the 8x8 transform; its slower modes took more than a second per frame.

| Encoder | niklas PSNR | niklas SSIM | crowd PSNR | crowd SSIM | sports PSNR | sports SSIM |
|---|--:|--:|--:|--:|--:|--:|
| effort 1 | **+48.9%** | **+54.6%** | **+54.7%** | **+81.2%** | **+48.1%** | **+50.5%** |
| effort 3 | **+18.2%** | **+12.3%** | **+15.0%** | **+20.3%** | **+29.2%** | **+29.3%** |
| effort 5 | **+3.9%** | **+2.9%** | **+1.7%** | **+14.3%** | **+17.3%** | **+20.2%** |
| effort 7 | **+2.6%** | **+3.4%** | **+1.4%** | **+14.3%** | **+18.7%** | **+23.1%** |
| effort 9 | **+2.0%** | **+2.7%** | **+1.4%** | **+14.2%** | **+18.8%** | **+23.3%** |
| x264 superfast | +57.8% | +43.4% | +50.3% | +41.6% | +54.6% | +44.1% |
| x264 medium | 0 | 0 | 0 | 0 | 0 | 0 |
| x264 slower | -10.5% | -9.9% | -7.8% | -7.3% | -8.9% | -8.5% |
| go.264 | +27.3% | +55.7% | +21.4% | +61.4% | +24.5% | +62.4% |

Speed in frames per second at a constant rate factor of 25, and what each frame allocates on 4 CPUs.

| Encoder | niklas, 1 CPU | niklas, 4 CPUs | crowd, 1 CPU | crowd, 4 CPUs | sports, 1 CPU | sports, 4 CPUs | Memory per frame |
|---|--:|--:|--:|--:|--:|--:|--:|
| effort 1 | 34.3 | 118.2 | 84.7 | 189.4 | 42.3 | 159.6 | 1.1 MB, 50 allocations |
| effort 3 | 21.0 | 60.2 | 53.5 | 149.0 | 27.6 | 84.6 | 1.8 MB, 92 allocations |
| effort 5 | 18.1 | 44.8 | 39.4 | 88.6 | 23.7 | 61.3 | 2.4 MB, 104 allocations |
| effort 7 | 12.5 | 27.3 | 21.7 | 44.9 | 15.8 | 34.6 | 2.8 MB, 113 allocations |
| effort 9 | 11.4 | 24.6 | 16.8 | 35.7 | 14.0 | 29.6 | 2.9 MB, 115 allocations |
| x264 superfast | 119 | 288 | 510 | 909 | 186 | 479 |  |
| x264 medium | 28 | 58 | 82 | 193 | 41 | 106 |  |
| x264 slower | 11 | 25 | 25 | 61 | 15 | 44 |  |
| go.264 | 2.0 | 2.0 | 4.7 | 4.6 | 2.4 | 2.4 | 6.2 MB, 50741 allocations |

The clips are niklas (1280x720, 60 frames), crowd (640x360, 100 frames), sports (608x1080, 90 frames). They are not part of the repository.
