# Benchmarks

Made by `bench/report.py` with go1.27.5 and `GOEXPERIMENT=simd` on 4 threads of a virtual machine (Intel(R) Xeon(R) Processor). FFmpeg, x264 and x265 are C and assembly and are here as a reference.

The clips are niklas (1280x720, 60 frames), crowd (640x360, 100 frames), sports (1080x608, 90 frames). They are not part of the repository.

Losses are in **bold**: where another Go library, or the preset medium of x264 or x265, does better.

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

The clips are niklas (1280x720, 60 frames), crowd (640x360, 100 frames), sports (1080x608, 90 frames). They are not part of the repository.

## H.265 decoding

Frames per second. Streams are from x265: the preset medium at 8 bits, and `10` for 10 bits.

| Stream | CPUs | notnil/vid | gen2brain/h265 | FFmpeg |
|---|--:|--:|--:|--:|
| niklas | 1 | 274 | 79 | 353 |
| niklas | 4 | 653 | 235 | 759 |
| crowd | 1 | 517 | 183 | 714 |
| crowd | 4 | 1002 | 374 | 1020 |
| sports1080 | 1 | 63 | 20 | 81 |
| sports1080 | 4 | 212 | 72 | 251 |
| sports1080-10 | 1 | 42 | 16 | 66 |
| sports1080-10 | 4 | 145 | 59 | 204 |

Memory for decoding a whole stream on 4 CPUs: megabytes allocated, and number of allocations.

| Stream | notnil/vid | gen2brain/h265 |
|---|--:|--:|
| niklas | 14 MB, 1203 | 55 MB, 117509 |
| crowd | 5 MB, 1772 | 44 MB, 38542 |
| sports1080 | 34 MB, 1637 | 151 MB, 884669 |
| sports1080-10 | 55 MB, 1637 | 132 MB, 7285 |

## H.265 encoding

How much larger files are than those of x265 with the preset medium, on average at equal quality (BD rate over the constant rate factors 22 to 37). x265 runs with `-tune ssim`. Less is better. gen2brain/h265 makes key frames only, here with sample adaptive offsets and one quantizer for all blocks, which favors PSNR. For it there is a line for this library with key frames only as well. Eyevinn/hi265 is missing, as it decodes and encodes only parts of the format.

| Encoder | niklas PSNR | niklas SSIM | crowd PSNR | crowd SSIM | sports PSNR | sports SSIM |
|---|--:|--:|--:|--:|--:|--:|
| effort 1 | **+67.5%** | **+75.2%** | **+38.7%** | **+28.9%** | **+28.1%** | **+26.8%** |
| effort 3 | **+27.2%** | **+27.0%** | **+15.5%** | **+7.8%** | **+5.1%** | **+1.3%** |
| effort 5 | **+12.6%** | **+8.8%** | **+4.3%** | **+0.6%** | -4.1% | -7.0% |
| effort 7 | **+8.0%** | **+3.9%** | -0.3% | -4.0% | -6.3% | -10.4% |
| effort 9 | **+6.6%** | **+2.8%** | -1.8% | -5.7% | -7.3% | -10.9% |
| x265 superfast | +21.0% | +31.7% | +5.9% | +11.7% | +6.5% | +16.5% |
| x265 medium | 0 | 0 | 0 | 0 | 0 | 0 |
| x265 slower | -20.1% | -17.1% | -19.6% | -12.1% | -20.7% | -17.1% |
| effort 5, key frames | **+369.2%** | **+392.3%** | **+312.4%** | **+348.2%** | **+70.6%** | **+72.3%** |
| gen2brain/h265 | +339.0% | +447.4% | +256.0% | +381.9% | +56.2% | +79.2% |

Speed in frames per second at a constant rate factor of 28, and what each frame allocates on 4 CPUs.

| Encoder | niklas, 1 CPU | niklas, 4 CPUs | crowd, 1 CPU | crowd, 4 CPUs | sports, 1 CPU | sports, 4 CPUs | Memory per frame |
|---|--:|--:|--:|--:|--:|--:|--:|
| effort 1 | 25.2 | 92.9 | 70.0 | 251.6 | 21.4 | 82.0 | 1.5 MB, 111 allocations |
| effort 3 | 16.7 | 63.6 | 36.9 | 129.7 | 9.4 | 36.9 | 2.0 MB, 126 allocations |
| effort 5 | 11.9 | 46.1 | 24.9 | 67.9 | 6.6 | 25.8 | 2.6 MB, 140 allocations |
| effort 7 | 5.8 | 22.6 | 11.7 | 30.8 | 2.8 | 11.1 | 3.0 MB, 148 allocations |
| effort 9 | 3.1 | 11.8 | 5.6 | 14.4 | 1.3 | 5.2 | 3.1 MB, 151 allocations |
| x265 superfast | 29 | 103 | 81 | 243 | 20 | 72 |  |
| x265 medium | 16 | 54 | 46 | 120 | 10 | 36 |  |
| x265 slower | 1 | 5 | 3 | 8 | 1 | 3 |  |
| effort 5, key frames | 5.1 | 19.8 | 8.9 | 34.9 | 4.6 | 18.2 | 2.5 MB, 127 allocations |
| gen2brain/h265 | 1.3 | 3.7 | 2.5 | 6.1 | 1.2 | 3.5 | 2.7 MB, 13973 allocations |
