# Benchmarks

Made by `bench/report.py` with go1.27.5 and `GOEXPERIMENT=simd` on 4 threads of a virtual machine (Intel(R) Xeon(R) Processor). FFmpeg, x264, x265, vpxenc, aomenc and SVT-AV1 are C and assembly and are here as a reference.

The clips are niklas (1280x720, 60 frames), crowd (640x360, 100 frames), sports (608x1080, 90 frames). They are not part of the repository.

Losses are in **bold**: where another Go library, the preset medium of x264 or x265, vpxenc with cpu-used 1, or aomenc with cpu-used 6, does better.

## H.264 decoding

Frames per second. Streams are from x264: High profile with CABAC and B frames, and `base` for the Baseline profile.

| Stream | CPUs | notnil/vid | gen2brain/h264 | oops1/go.264 | thesyncim/goh264 | FFmpeg |
|---|--:|--:|--:|--:|--:|--:|
| niklas | 1 | 213 | 109 | 90 | 106 | 387 |
| niklas | 4 | 744 | 266 | 91 | 106 | 870 |
| niklas-base | 1 | 280 | 114 | 124 | 100 | 513 |
| niklas-base | 4 | 990 | 382 | 132 | 100 | 1176 |
| crowd | 1 | 494 | 255 | 238 | 259 | 769 |
| crowd | 4 | 1610 | 629 | 244 | 259 | 1333 |
| sports1080 | 1 | 102 | 46 | 42 | 38 | 181 |
| sports1080 | 4 | 374 | 126 | 41 | 39 | 471 |

Memory for decoding a whole stream on 4 CPUs: megabytes allocated, and number of allocations.

| Stream | notnil/vid | gen2brain/h264 | oops1/go.264 | thesyncim/goh264 |
|---|--:|--:|--:|--:|
| niklas | **23 MB, 2617** | 31 MB, 755 | 166 MB, 11399 | 224 MB, 2210 |
| niklas-base | **21 MB, 1626** | 26 MB, 617 | 167 MB, 10934 | 226 MB, 2011 |
| crowd | **7 MB, 3868** | 8 MB, 1142 | 81 MB, 4784 | 106 MB, 3574 |
| sports1080 | **50 MB, 3707** | 69 MB, 1045 | 534 MB, 37352 | 744 MB, 3249 |

## H.264 encoding

How much larger files are than those of x264 with the preset medium, on average at equal quality (BD rate over the constant rate factors 20 to 35). x264 runs with `-tune ssim`. Less is better. go.264 runs with its defaults plus CABAC and the 8x8 transform; its slower modes took more than a second per frame.

| Encoder | niklas PSNR | niklas SSIM | crowd PSNR | crowd SSIM | sports PSNR | sports SSIM |
|---|--:|--:|--:|--:|--:|--:|
| effort 1 | **+46.4%** | **+53.6%** | **+55.4%** | **+74.9%** | **+41.9%** | **+45.2%** |
| effort 3 | **+13.0%** | **+9.3%** | **+11.4%** | **+14.8%** | **+16.8%** | **+16.7%** |
| effort 5 | -0.6% | **+0.5%** | -1.6% | **+9.2%** | **+6.5%** | **+9.3%** |
| effort 7 | -4.1% | -0.2% | -3.1% | **+8.5%** | **+4.8%** | **+9.5%** |
| effort 9 | -4.7% | -0.9% | -3.1% | **+8.7%** | **+4.4%** | **+9.2%** |
| x264 superfast | +57.8% | +43.4% | +49.6% | +41.2% | +54.6% | +44.1% |
| x264 medium | 0 | 0 | 0 | 0 | 0 | 0 |
| x264 slower | -10.5% | -9.9% | -8.3% | -7.5% | -8.9% | -8.5% |
| go.264 | +27.3% | +55.7% | +21.0% | +61.3% | +24.5% | +62.4% |

Speed in frames per second at quality 25, and what each frame allocates on 4 CPUs.

| Encoder | niklas, 1 CPU | niklas, 4 CPUs | crowd, 1 CPU | crowd, 4 CPUs | sports, 1 CPU | sports, 4 CPUs | Memory per frame |
|---|--:|--:|--:|--:|--:|--:|--:|
| effort 1 | 39.7 | 137.6 | 123.7 | 306.4 | 42.1 | 161.4 | 1.1 MB, 49 allocations |
| effort 3 | 25.3 | 75.8 | 68.8 | 196.8 | 30.3 | 104.8 | 1.7 MB, 93 allocations |
| effort 5 | 20.9 | 54.9 | 47.2 | 111.0 | 24.9 | 79.2 | 2.4 MB, 107 allocations |
| effort 7 | 8.2 | 26.9 | 17.8 | 46.9 | 9.2 | 32.8 | 2.7 MB, 116 allocations |
| effort 9 | 7.6 | 24.6 | 13.2 | 37.0 | 8.1 | 28.0 | 2.8 MB, 118 allocations |
| x264 superfast | 109.2 | 251.6 | 434.9 | 697.3 | 166.3 | 373.1 |  |
| x264 medium | 27.5 | 55.7 | 78.7 | 178.4 | 40.4 | 99.7 |  |
| x264 slower | 10.2 | 25.0 | 24.8 | 59.5 | 15.3 | 42.6 |  |
| go.264 | 2.0 | 2.0 | 4.6 | 4.6 | 2.4 | 2.4 | 6.2 MB, 50740 allocations |

## H.265 decoding

Frames per second. Streams are from x265: the preset medium at 8 bits, and `10` for 10 bits.

| Stream | CPUs | notnil/vid | gen2brain/h265 | FFmpeg |
|---|--:|--:|--:|--:|
| niklas | 1 | 344 | 79 | 347 |
| niklas | 4 | 1013 | 232 | 682 |
| crowd | 1 | 625 | 182 | 730 |
| crowd | 4 | 1162 | 372 | 1020 |
| sports1080 | 1 | 144 | 39 | 147 |
| sports1080 | 4 | 594 | 144 | 433 |
| sports1080-10 | 1 | 104 | 17 | 103 |
| sports1080-10 | 4 | 409 | 67 | 337 |

Memory for decoding a whole stream on 4 CPUs: megabytes allocated, and number of allocations.

| Stream | notnil/vid | gen2brain/h265 |
|---|--:|--:|
| niklas | 21 MB, 1345 | 55 MB, 117502 |
| crowd | 7 MB, 1831 | 44 MB, 38514 |
| sports1080 | 42 MB, 1753 | 116 MB, 391769 |
| sports1080-10 | 74 MB, 1771 | 129 MB, 8247 |

## H.265 encoding

How much larger files are than those of x265 with the preset medium, on average at equal quality (BD rate over the constant rate factors 22 to 37). x265 runs with `-tune ssim`. Less is better. gen2brain/h265 makes key frames only, here with sample adaptive offsets and one quantizer for all blocks, which favors PSNR. For it there is a line for this library with key frames only as well. Eyevinn/hi265 is missing, as it decodes and encodes only parts of the format.

| Encoder | niklas PSNR | niklas SSIM | crowd PSNR | crowd SSIM | sports PSNR | sports SSIM |
|---|--:|--:|--:|--:|--:|--:|
| effort 1 | **+71.8%** | **+85.5%** | **+37.9%** | **+26.2%** | **+69.2%** | **+61.2%** |
| effort 3 | **+26.0%** | **+21.6%** | **+13.0%** | **+4.2%** | **+35.2%** | **+29.8%** |
| effort 5 | **+7.8%** | **+1.5%** | -0.6% | -5.8% | **+16.0%** | **+12.6%** |
| effort 7 | **+7.1%** | **+0.7%** | -2.5% | -8.0% | **+16.4%** | **+12.3%** |
| effort 9 | **+5.2%** | -1.1% | -3.8% | -9.3% | **+14.6%** | **+11.0%** |
| x265 superfast | +21.0% | +31.7% | +5.9% | +11.7% | +17.1% | +31.0% |
| x265 medium | 0 | 0 | 0 | 0 | 0 | 0 |
| x265 slower | -20.1% | -17.1% | -19.6% | -12.1% | -19.6% | -15.1% |
| effort 5, key frames | **+356.8%** | **+370.7%** | **+305.1%** | **+320.6%** | **+412.5%** | **+413.7%** |
| gen2brain/h265 | +339.0% | +447.4% | +256.0% | +381.9% | +410.4% | +507.4% |

Speed in frames per second at quality 28, and what each frame allocates on 4 CPUs.

| Encoder | niklas, 1 CPU | niklas, 4 CPUs | crowd, 1 CPU | crowd, 4 CPUs | sports, 1 CPU | sports, 4 CPUs | Memory per frame |
|---|--:|--:|--:|--:|--:|--:|--:|
| effort 1 | 27.8 | 104.5 | 76.5 | 272.7 | 35.8 | 135.4 | 1.6 MB, 113 allocations |
| effort 3 | 18.1 | 69.6 | 39.4 | 138.9 | 22.1 | 84.9 | 2.0 MB, 126 allocations |
| effort 5 | 9.2 | 35.6 | 19.1 | 54.6 | 13.9 | 53.4 | 2.6 MB, 140 allocations |
| effort 7 | 6.5 | 25.7 | 13.1 | 36.2 | 9.9 | 38.3 | 3.0 MB, 148 allocations |
| effort 9 | 4.0 | 15.7 | 7.5 | 20.7 | 5.4 | 20.9 | 3.2 MB, 154 allocations |
| x265 superfast | 28.8 | 100.4 | 78.4 | 215.5 | 51.3 | 166.3 |  |
| x265 medium | 15.9 | 52.6 | 44.8 | 113.8 | 23.2 | 78.6 |  |
| x265 slower | 1.4 | 5.1 | 3.0 | 7.6 | 1.8 | 6.7 |  |
| effort 5, key frames | 6.5 | 25.5 | 12.5 | 48.9 | 7.9 | 31.2 | 2.5 MB, 126 allocations |
| gen2brain/h265 | 1.3 | 3.7 | 2.5 | 6.1 | 1.7 | 4.7 | 2.7 MB, 13973 allocations |

## VP8 decoding

Frames per second. Streams are from vpxenc in two passes.

| Stream | CPUs | notnil/vid | gen2brain/vpx | thesyncim/govpx | FFmpeg |
|---|--:|--:|--:|--:|--:|
| niklas | 1 | 312 | 285 | 223 | 380 |
| niklas | 4 | 1039 | 982 | 305 | 896 |
| crowd | 1 | 1255 | 1123 | 870 | 1389 |
| crowd | 4 | 2939 | 2925 | 1010 | 2381 |
| sports1080 | 1 | 179 | 156 | 120 | 236 |
| sports1080 | 4 | 601 | 518 | 170 | 545 |

Memory for decoding a whole stream on 4 CPUs: megabytes allocated, and number of allocations.

| Stream | notnil/vid | gen2brain/vpx | thesyncim/govpx |
|---|--:|--:|--:|
| niklas | **12 MB, 643** | 14 MB, 719 | 10 MB, 108 |
| crowd | **3 MB, 910** | 5 MB, 1090 | 3 MB, 152 |
| sports1080 | **28 MB, 880** | 29 MB, 1051 | 22 MB, 139 |

## VP8 encoding

How much larger files are than those of vpxenc with `--good --cpu-used=1`, on average at equal quality (BD rate). vpxenc makes two passes at a constant quality, with alternate references from 25 frames ahead. Less is better. govpx makes two passes too, but without alternate references: with them, version 0.5.3 returned an error or damaged pictures for two of these clips. gen2brain/vpx refers only to the frame before.

| Encoder | niklas PSNR | niklas SSIM | crowd PSNR | crowd SSIM | sports PSNR | sports SSIM |
|---|--:|--:|--:|--:|--:|--:|
| effort 1 | **+29.8%** | **+25.5%** | **+24.7%** | **+39.3%** | **+21.9%** | **+9.5%** |
| effort 3 | **+4.5%** | -4.3% | **+15.2%** | **+16.0%** | -8.5% | -22.9% |
| effort 5 | -4.3% | -8.2% | -0.2% | **+5.0%** | -16.8% | -27.5% |
| effort 7 | -7.6% | -10.8% | -4.2% | **+0.8%** | -18.5% | -28.6% |
| effort 9 | -9.7% | -13.1% | -4.7% | -0.2% | -18.8% | -28.8% |
| vpxenc cpu-used 4 | +21.1% | +33.1% | +19.9% | +26.3% | +17.9% | +21.9% |
| vpxenc cpu-used 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| vpxenc cpu-used 0 | +0.1% | -2.3% | -1.6% | -2.0% | -1.5% | -3.2% |
| gen2brain/vpx | n/a | +302.1% | +451.1% | +357.1% | n/a | n/a |
| thesyncim/govpx, cpu-used 1 | +23.7% | +36.6% | +4.0% | +9.8% | -1.2% | -7.6% |
| thesyncim/govpx, cpu-used 4 | +42.7% | +71.8% | +27.7% | +42.7% | +26.2% | +18.5% |

Speed in frames per second at quality 30, and what each frame allocates on 4 CPUs.

| Encoder | niklas, 1 CPU | niklas, 4 CPUs | crowd, 1 CPU | crowd, 4 CPUs | sports, 1 CPU | sports, 4 CPUs | Memory per frame |
|---|--:|--:|--:|--:|--:|--:|--:|
| effort 1 | 34.4 | 91.9 | 104.3 | 197.1 | 48.9 | 100.6 | 1.0 MB, 112 allocations |
| effort 3 | 21.6 | 61.7 | 66.8 | 149.4 | 29.8 | 83.2 | 1.4 MB, 209 allocations |
| effort 5 | 10.9 | 34.7 | 30.7 | 82.6 | 13.9 | 41.1 | 1.8 MB, 211 allocations |
| effort 7 | 7.2 | 21.7 | 20.1 | 58.0 | 8.9 | 29.6 | 2.1 MB, 215 allocations |
| effort 9 | 6.0 | 19.9 | 16.1 | 49.1 | 7.2 | 24.9 | 2.4 MB, 218 allocations |
| vpxenc cpu-used 4 | 34.2 | 43.3 | 96.8 | 140.6 | 41.4 | 52.8 |  |
| vpxenc cpu-used 1 | 12.4 | 27.0 | 20.5 | 56.0 | 14.6 | 33.0 |  |
| vpxenc cpu-used 0 | 9.9 | 23.6 | 12.8 | 38.7 | 10.9 | 27.2 |  |
| gen2brain/vpx | 12.7 | 12.6 | 30.6 | 30.9 | 16.7 | 16.3 | 0.3 MB, 5 allocations |
| thesyncim/govpx, cpu-used 1 | 4.4 | 10.5 | 7.1 | 20.8 | 5.2 | 12.3 | 1.2 MB, 3 allocations |
| thesyncim/govpx, cpu-used 4 | 15.0 | 19.5 | 42.3 | 64.9 | 17.4 | 22.0 | 1.2 MB, 3 allocations |

## VP9 decoding

Frames per second. Streams are from vpxenc in two passes at 8 bits, and `crowd10` at 10 bits.

| Stream | CPUs | notnil/vid | gen2brain/vpx | thesyncim/govpx | FFmpeg |
|---|--:|--:|--:|--:|--:|
| niklas | 1 | 331 | 169 | 161 | 408 |
| niklas | 4 | 965 | 386 | 296 | 811 |
| crowd | 1 | 385 | 242 | 224 | 444 |
| crowd | 4 | 1161 | 392 | 357 | 694 |
| sports1080 | 1 | 184 | 83 | 79 | 228 |
| sports1080 | 4 | 612 | 204 | 157 | 500 |
| crowd10 | 1 | 257 | 74 | 82 | 413 |
| crowd10 | 4 | 697 | 133 | 137 | 649 |

Memory for decoding a whole stream on 4 CPUs: megabytes allocated, and number of allocations.

| Stream | notnil/vid | gen2brain/vpx | thesyncim/govpx |
|---|--:|--:|--:|
| niklas | **30 MB, 2087** | 81 MB, 532795 | 10 MB, 149 |
| crowd | **17 MB, 2453** | 107 MB, 618879 | 3 MB, 188 |
| sports1080 | **61 MB, 2841** | 200 MB, 1396959 | 21 MB, 186 |
| crowd10 | **28 MB, 2482** | 137 MB, 519187 | 6 MB, 184 |

## VP9 encoding

How much larger files are than those of vpxenc with `--good --cpu-used=1`, on average at equal quality (BD rate). vpxenc makes two passes at a constant quality, with alternate references from 25 frames ahead. Less is better. govpx makes two passes too. It runs with cpu-used 2, as version 0.5.3 made damaged streams of the clip sports with cpu-used 1. gen2brain/vpx only decodes VP9.

| Encoder | niklas PSNR | niklas SSIM | crowd PSNR | crowd SSIM | sports PSNR | sports SSIM |
|---|--:|--:|--:|--:|--:|--:|
| effort 1 | **+64.5%** | **+81.4%** | **+22.2%** | **+26.0%** | **+24.2%** | **+12.9%** |
| effort 2 | **+28.4%** | **+29.8%** | -1.3% | **+3.3%** | **+9.2%** | -0.0% |
| effort 3 | **+18.8%** | **+15.2%** | -3.6% | -1.5% | **+2.4%** | -8.0% |
| effort 5 | **+7.1%** | **+2.2%** | -8.1% | -5.1% | -3.3% | -12.5% |
| effort 7 | **+5.9%** | **+1.0%** | -9.2% | -5.0% | -2.9% | -11.5% |
| effort 9 | **+5.2%** | **+0.3%** | -9.3% | -5.2% | -3.3% | -11.8% |
| vpxenc cpu-used 4 | +20.8% | +20.5% | +13.6% | +12.0% | +24.4% | +26.2% |
| vpxenc cpu-used 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| thesyncim/govpx, cpu-used 2 | +175.3% | +469.2% | +52.5% | +116.3% | +76.1% | +149.4% |
| thesyncim/govpx, cpu-used 4 | +316.5% | n/a | +53.4% | +118.0% | +81.1% | +157.0% |

Speed in frames per second at quality 30, and what each frame allocates on 4 CPUs.

| Encoder | niklas, 1 CPU | niklas, 4 CPUs | crowd, 1 CPU | crowd, 4 CPUs | sports, 1 CPU | sports, 4 CPUs | Memory per frame |
|---|--:|--:|--:|--:|--:|--:|--:|
| effort 1 | 20.9 | 57.3 | 46.9 | 104.1 | 28.8 | 72.8 | 1.9 MB, 182 allocations |
| effort 2 | 14.6 | 41.5 | 27.3 | 66.0 | 19.2 | 50.3 | 1.9 MB, 182 allocations |
| effort 3 | 8.3 | 23.6 | 16.7 | 39.9 | 10.9 | 29.2 | 2.1 MB, 186 allocations |
| effort 5 | 4.3 | 13.2 | 8.7 | 21.9 | 6.5 | 18.7 | 2.5 MB, 187 allocations |
| effort 7 | 1.8 | 5.9 | 3.5 | 9.5 | 2.8 | 9.1 | 2.8 MB, 190 allocations |
| effort 9 | 1.3 | 4.3 | 2.5 | 6.6 | 2.1 | 6.7 | 3.0 MB, 194 allocations |
| vpxenc cpu-used 4 | 5.4 | 13.8 | 13.3 | 34.7 | 7.7 | 17.8 |  |
| vpxenc cpu-used 1 | 2.5 | 6.9 | 4.1 | 12.2 | 2.9 | 7.7 |  |
| thesyncim/govpx, cpu-used 2 | 2.2 | 4.8 | 3.5 | 5.7 | 2.8 | 4.1 | 3.7 MB, 14 allocations |
| thesyncim/govpx, cpu-used 4 | 14.0 | 24.9 | 4.0 | 6.8 | 3.5 | 5.5 | 3.7 MB, 13 allocations |

## AV1 decoding

Frames per second. Streams are from aomenc in two passes at 8 bits, and `crowd10` at 10 bits.

| Stream | CPUs | notnil/vid | gen2brain/gav1d | FFmpeg |
|---|--:|--:|--:|--:|
| niklas | 1 | 190 | 152 | 355 |
| niklas | 4 | 460 | 210 | 632 |
| crowd | 1 | 264 | 212 | 444 |
| crowd | 4 | 448 | 283 | 588 |
| sports1080 | 1 | 75 | 59 | 186 |
| sports1080 | 4 | 267 | 92 | 404 |
| crowd10 | 1 | 181 | 74 | 325 |
| crowd10 | 4 | 450 | 101 | 452 |

Memory for decoding a whole stream on 4 CPUs: megabytes allocated, and number of allocations.

| Stream | notnil/vid | gen2brain/gav1d |
|---|--:|--:|
| niklas | **34 MB, 2312** | 63 MB, 2237 |
| crowd | 20 MB, 2989 | 36 MB, 3613 |
| sports1080 | **74 MB, 15552** | 124 MB, 3217 |
| crowd10 | 33 MB, 3550 | 54 MB, 3554 |

## AV1 encoding

How much larger files are than those of aomenc 3.8 with `--good --cpu-used=6`, on average at equal quality (BD rate). aomenc makes two passes at a constant quality, and SVT-AV1 1.7 one, with `tune=1`. Less is better. gen2brain/gav1d makes key frames only, here with speed 4 of 0 to 10. For it there is a line for this library with key frames only as well. Efforts 8 and 9 take longer than 7 and save about 1%.

| Encoder | niklas PSNR | niklas SSIM | crowd PSNR | crowd SSIM | sports PSNR | sports SSIM |
|---|--:|--:|--:|--:|--:|--:|
| effort 1 | **+118.1%** | **+107.7%** | **+44.9%** | **+18.0%** | **+43.4%** | **+20.9%** |
| effort 2 | **+58.4%** | **+39.6%** | **+15.0%** | -3.4% | **+24.4%** | **+5.7%** |
| effort 3 | **+44.4%** | **+25.2%** | **+10.6%** | -9.4% | **+14.6%** | -3.4% |
| effort 5 | **+20.6%** | **+8.8%** | **+1.1%** | -13.6% | **+7.2%** | -7.9% |
| effort 7 | **+13.7%** | **+4.7%** | -5.1% | -18.6% | **+5.0%** | -8.9% |
| aomenc cpu-used 6 | 0 | 0 | 0 | 0 | 0 | 0 |
| aomenc cpu-used 4 | -10.9% | -15.1% | -8.9% | -8.3% | -22.4% | -24.0% |
| SVT-AV1 preset 10 | +56.7% | +66.3% | +9.8% | +1.6% | +23.9% | +15.0% |
| SVT-AV1 preset 8 | +30.8% | +30.3% | +3.4% | -2.5% | +7.0% | -3.3% |
| SVT-AV1 preset 5 | +2.0% | +0.5% | -8.4% | -13.9% | -17.0% | -27.7% |
| effort 5, key frames | **+461.2%** | **+514.1%** | **+281.1%** | **+322.0%** | **+495.5%** | **+488.2%** |
| gen2brain/gav1d | +540.3% | +666.5% | +297.1% | +365.4% | +548.7% | +615.5% |

Speed in frames per second at quality 30, and what each frame allocates on 4 CPUs.

| Encoder | niklas, 1 CPU | niklas, 4 CPUs | crowd, 1 CPU | crowd, 4 CPUs | sports, 1 CPU | sports, 4 CPUs | Memory per frame |
|---|--:|--:|--:|--:|--:|--:|--:|
| effort 1 | 17.9 | 45.0 | 40.5 | 78.3 | 23.3 | 54.2 | 2.1 MB, 3195 allocations |
| effort 2 | 11.3 | 29.0 | 20.2 | 42.6 | 13.2 | 31.2 | 2.1 MB, 5250 allocations |
| effort 3 | 5.9 | 15.3 | 10.2 | 22.2 | 7.0 | 17.2 | 2.5 MB, 7744 allocations |
| effort 5 | 2.7 | 7.6 | 4.9 | 11.1 | 3.8 | 9.2 | 3.1 MB, 11636 allocations |
| effort 7 | 0.4 | 1.3 | 0.7 | 1.6 | 0.5 | 1.5 | 4.0 MB, 26832 allocations |
| aomenc cpu-used 6 | 2.1 | 5.8 | 8.4 | 17.9 | 6.0 | 16.2 |  |
| aomenc cpu-used 4 | 1.0 | 2.0 | 1.8 | 3.7 | 2.1 | 3.8 |  |
| SVT-AV1 preset 10 | 30.2 | 79.9 | 32.4 | 83.7 | 36.1 | 99.5 |  |
| SVT-AV1 preset 8 | 16.4 | 47.8 | 22.0 | 61.6 | 20.8 | 62.2 |  |
| SVT-AV1 preset 5 | 3.0 | 8.8 | 4.3 | 13.3 | 4.2 | 12.5 |  |
| effort 5, key frames | 1.6 | 5.0 | 3.1 | 8.3 | 2.0 | 6.3 | 4.1 MB, 46471 allocations |
| gen2brain/gav1d | 2.6 | 2.6 | 6.5 | 6.5 | 3.4 | 3.4 | 2.3 MB, 48 allocations |
