# Benchmarks

Made by `bench/report.py` with go1.27.5 and `GOEXPERIMENT=simd` on 4 threads of a virtual machine (Intel(R) Xeon(R) Processor). FFmpeg and x264 are C and assembly and are here as a reference.

Losses are in **bold**: where another Go library, or x264 at the setting it is compared with, does better.

## H.264 decoding

Frames per second. Streams are from x264: High profile with CABAC and B frames, and `base` for the Baseline profile.

| Stream | CPUs | notnil/vid | gen2brain/h264 | oops1/go.264 | thesyncim/goh264 | FFmpeg |
|---|--:|--:|--:|--:|--:|--:|
| niklas | 1 | 168 | 105 | 87 | 105 | 373 |
| niklas | 4 | 476 | 260 | 88 | 105 | 811 |
| niklas-base | 1 | 213 | 112 | 122 | 95 | 504 |
| niklas-base | 4 | 724 | 379 | 127 | 95 | 1200 |
| crowd | 1 | 411 | 256 | 235 | 255 | 758 |
| crowd | 4 | 1027 | 621 | 241 | 255 | 1449 |
| sports1080 | 1 | 43 | 24 | 24 | 30 | 79 |
| sports1080 | 4 | 147 | 79 | 25 | 30 | 254 |

Memory for decoding a whole stream on 4 CPUs: megabytes allocated, and number of allocations.

| Stream | notnil/vid | gen2brain/h264 | oops1/go.264 | thesyncim/goh264 |
|---|--:|--:|--:|--:|
| niklas | **18 MB, 2450** | 31 MB, 754 | 166 MB, 11391 | 224 MB, 2210 |
| niklas-base | **17 MB, 1628** | 26 MB, 618 | 167 MB, 10939 | 226 MB, 2011 |
| crowd | **7 MB, 3860** | 8 MB, 1146 | 81 MB, 4784 | 106 MB, 3574 |
| sports1080 | **44 MB, 3541** | 70 MB, 1037 | 545 MB, 23260 | 776 MB, 3268 |

## H.264 encoding

How much larger files are than those of x264 with the preset medium, on average at equal quality (BD rate over the constant rate factors 20 to 35). x264 runs with `-tune ssim`. Less is better. go.264 runs with its defaults plus CABAC and the 8x8 transform; its slower modes took more than a second per frame.

| Encoder | niklas PSNR | niklas SSIM | crowd PSNR | crowd SSIM | sports PSNR | sports SSIM |
|---|--:|--:|--:|--:|--:|--:|
| effort 1 | **+48.9%** | **+54.6%** | **+54.7%** | **+81.2%** | **+23.5%** | **+21.9%** |
| effort 3 | **+18.2%** | **+12.3%** | **+15.0%** | **+20.3%** | **+11.4%** | **+5.7%** |
| effort 5 | **+3.9%** | **+2.9%** | **+1.7%** | **+14.3%** | -3.7% | -2.0% |
| effort 7 | **+2.6%** | **+3.4%** | **+1.4%** | **+14.3%** | -5.6% | -3.7% |
| effort 9 | **+2.0%** | **+2.7%** | **+1.4%** | **+14.2%** | -6.0% | -4.2% |
| x264 superfast | +57.8% | +43.4% | +50.3% | +41.6% | +37.8% | +19.3% |
| x264 medium | 0 | 0 | 0 | 0 | 0 | 0 |
| x264 slower | -10.5% | -9.9% | -7.8% | -7.3% | -9.1% | -7.0% |
| go.264 | +27.3% | +55.7% | +21.4% | +61.4% | +0.8% | +22.7% |

Speed in frames per second at a constant rate factor of 25, and what each frame allocates on 4 CPUs.

| Encoder | niklas, 1 CPU | niklas, 4 CPUs | crowd, 1 CPU | crowd, 4 CPUs | sports, 1 CPU | sports, 4 CPUs | Memory per frame |
|---|--:|--:|--:|--:|--:|--:|--:|
| effort 1 | 34.0 | 118.6 | 84.5 | 190.5 | 24.6 | 91.6 | 1.1 MB, 50 allocations |
| effort 3 | 21.0 | 59.9 | 53.6 | 148.2 | 14.5 | 52.3 | 1.8 MB, 92 allocations |
| effort 5 | 18.1 | 44.6 | 39.3 | 88.6 | 10.6 | 34.1 | 2.4 MB, 104 allocations |
| effort 7 | 12.5 | 27.1 | 21.6 | 44.4 | 5.9 | 16.9 | 2.8 MB, 113 allocations |
| effort 9 | 11.3 | 24.0 | 16.6 | 34.7 | 5.1 | 14.9 | 2.9 MB, 115 allocations |
| x264 superfast | 118 | 300 | 508 | 943 | 120 | 319 |  |
| x264 medium | 28 | 56 | 81 | 185 | 22 | 58 |  |
| x264 slower | 10 | 25 | 25 | 60 | 6 | 17 |  |
| go.264 | 2.0 | 2.0 | 4.6 | 4.6 | 1.6 | 1.6 | 6.2 MB, 50740 allocations |

The clips are niklas (1280x720, 60 frames), crowd (640x360, 100 frames), sports (1080x608, 90 frames). They are not part of the repository.
