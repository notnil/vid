# Benchmarks

Made by `bench/report.py` with go1.27.5 and `GOEXPERIMENT=simd` on 4 threads of a virtual machine (Intel(R) Xeon(R) Processor). FFmpeg, x264, x265, vpxenc, aomenc and SVT-AV1 are C and assembly and are here as a reference.

The clips are niklas (1280x720, 60 frames), crowd (640x360, 100 frames), sports (608x1080, 90 frames). They are not part of the repository.

Losses are in **bold**: where another Go library, the preset medium of x264 or x265, vpxenc with cpu-used 1, or aomenc with cpu-used 6, does better.

## H.264 decoding

Frames per second. Streams are from x264: High profile with CABAC and B frames, and `base` for the Baseline profile.

| Stream | CPUs | notnil/vid | gen2brain/h264 | oops1/go.264 | thesyncim/goh264 | FFmpeg |
|---|--:|--:|--:|--:|--:|--:|
| niklas | 1 | 166 | 103 | 86 | 101 | 375 |
| niklas | 4 | 474 | 261 | 89 | 104 | 833 |
| niklas-base | 1 | 212 | 110 | 120 | 95 | 504 |
| niklas-base | 4 | 723 | 362 | 125 | 97 | 1091 |
| crowd | 1 | 413 | 255 | 234 | 250 | 758 |
| crowd | 4 | 995 | 623 | 239 | 254 | 1471 |
| sports1080 | 1 | 77 | 43 | 39 | 37 | 168 |
| sports1080 | 4 | 241 | 124 | 37 | 37 | 452 |

Memory for decoding a whole stream on 4 CPUs: megabytes allocated, and number of allocations.

| Stream | notnil/vid | gen2brain/h264 | oops1/go.264 | thesyncim/goh264 |
|---|--:|--:|--:|--:|
| niklas | **19 MB, 2533** | 31 MB, 756 | 166 MB, 11393 | 224 MB, 2210 |
| niklas-base | **17 MB, 1624** | 26 MB, 618 | 167 MB, 10947 | 226 MB, 2011 |
| crowd | **7 MB, 3820** | 8 MB, 1146 | 81 MB, 4784 | 106 MB, 3574 |
| sports1080 | **41 MB, 3557** | 69 MB, 1053 | 534 MB, 37363 | 744 MB, 3249 |

## H.264 encoding

How much larger files are than those of x264 with the preset medium, on average at equal quality (BD rate over the constant rate factors 20 to 35). x264 runs with `-tune ssim`. Less is better. go.264 runs with its defaults plus CABAC and the 8x8 transform; its slower modes took more than a second per frame.

| Encoder | niklas PSNR | niklas SSIM | crowd PSNR | crowd SSIM | sports PSNR | sports SSIM |
|---|--:|--:|--:|--:|--:|--:|
| effort 1 | **+44.7%** | **+51.9%** | **+55.3%** | **+74.7%** | **+41.1%** | **+44.8%** |
| effort 3 | **+11.5%** | **+7.9%** | **+10.9%** | **+14.7%** | **+16.6%** | **+17.2%** |
| effort 5 | -1.6% | -0.4% | -2.2% | **+9.1%** | **+6.1%** | **+9.3%** |
| effort 7 | -4.1% | -0.2% | -3.1% | **+8.5%** | **+4.8%** | **+9.5%** |
| effort 9 | -4.7% | -0.9% | -3.1% | **+8.7%** | **+4.4%** | **+9.2%** |
| x264 superfast | +57.8% | +43.4% | +49.6% | +41.2% | +54.6% | +44.1% |
| x264 medium | 0 | 0 | 0 | 0 | 0 | 0 |
| x264 slower | -10.5% | -9.9% | -8.3% | -7.5% | -8.9% | -8.5% |
| go.264 | +27.3% | +55.7% | +21.0% | +61.3% | +24.5% | +62.4% |

Speed in frames per second at quality 25, and what each frame allocates on 4 CPUs.

| Encoder | niklas, 1 CPU | niklas, 4 CPUs | crowd, 1 CPU | crowd, 4 CPUs | sports, 1 CPU | sports, 4 CPUs | Memory per frame |
|---|--:|--:|--:|--:|--:|--:|--:|
| effort 1 | 31.4 | 112.9 | 81.6 | 196.7 | 33.8 | 130.0 | 1.1 MB, 49 allocations |
| effort 3 | 18.9 | 60.1 | 49.0 | 146.2 | 21.3 | 76.9 | 1.7 MB, 95 allocations |
| effort 5 | 15.8 | 45.7 | 36.1 | 92.0 | 17.2 | 58.3 | 2.4 MB, 107 allocations |
| effort 7 | 7.6 | 25.6 | 16.7 | 45.6 | 8.5 | 31.1 | 2.8 MB, 116 allocations |
| effort 9 | 7.0 | 23.3 | 12.4 | 35.8 | 7.5 | 26.8 | 2.8 MB, 118 allocations |
| x264 superfast | 108.4 | 249.1 | 423.0 | 691.2 | 167.3 | 358.0 |  |
| x264 medium | 27.5 | 54.8 | 78.5 | 174.7 | 40.4 | 98.3 |  |
| x264 slower | 10.3 | 24.6 | 24.6 | 59.1 | 15.2 | 42.7 |  |
| go.264 | 2.0 | 2.0 | 4.6 | 4.6 | 2.4 | 2.4 | 6.2 MB, 50740 allocations |

## H.265 decoding

Frames per second. Streams are from x265: the preset medium at 8 bits, and `10` for 10 bits.

| Stream | CPUs | notnil/vid | gen2brain/h265 | FFmpeg |
|---|--:|--:|--:|--:|
| niklas | 1 | 280 | 81 | 375 |
| niklas | 4 | 660 | 240 | 741 |
| crowd | 1 | 526 | 185 | 735 |
| crowd | 4 | 1010 | 380 | 1010 |
| sports1080 | 1 | 137 | 41 | 169 |
| sports1080 | 4 | 426 | 146 | 455 |
| sports1080-10 | 1 | 85 | 18 | 117 |
| sports1080-10 | 4 | 279 | 68 | 340 |

Memory for decoding a whole stream on 4 CPUs: megabytes allocated, and number of allocations.

| Stream | notnil/vid | gen2brain/h265 |
|---|--:|--:|
| niklas | 14 MB, 1207 | 55 MB, 117474 |
| crowd | 5 MB, 1753 | 44 MB, 38547 |
| sports1080 | 32 MB, 1650 | 116 MB, 391796 |
| sports1080-10 | 51 MB, 1618 | 129 MB, 8237 |

## H.265 encoding

How much larger files are than those of x265 with the preset medium, on average at equal quality (BD rate over the constant rate factors 22 to 37). x265 runs with `-tune ssim`. Less is better. gen2brain/h265 makes key frames only, here with sample adaptive offsets and one quantizer for all blocks, which favors PSNR. For it there is a line for this library with key frames only as well. Eyevinn/hi265 is missing, as it decodes and encodes only parts of the format.

| Encoder | niklas PSNR | niklas SSIM | crowd PSNR | crowd SSIM | sports PSNR | sports SSIM |
|---|--:|--:|--:|--:|--:|--:|
| effort 1 | **+71.8%** | **+85.5%** | **+37.9%** | **+26.2%** | **+69.2%** | **+61.2%** |
| effort 3 | **+26.0%** | **+21.6%** | **+13.0%** | **+4.2%** | **+35.2%** | **+29.8%** |
| effort 5 | **+7.6%** | **+1.4%** | -0.6% | -5.5% | **+15.6%** | **+12.3%** |
| effort 7 | **+7.1%** | **+0.7%** | -2.5% | -8.0% | **+16.4%** | **+12.3%** |
| effort 9 | **+5.2%** | -1.1% | -3.8% | -9.3% | **+14.6%** | **+11.0%** |
| x265 superfast | +21.0% | +31.7% | +5.9% | +11.7% | +17.1% | +31.0% |
| x265 medium | 0 | 0 | 0 | 0 | 0 | 0 |
| x265 slower | -20.1% | -17.1% | -19.6% | -12.1% | -19.6% | -15.1% |
| effort 5, key frames | **+356.3%** | **+370.1%** | **+305.0%** | **+320.2%** | **+412.1%** | **+413.1%** |
| gen2brain/h265 | +339.0% | +447.4% | +256.0% | +381.9% | +410.4% | +507.4% |

Speed in frames per second at quality 28, and what each frame allocates on 4 CPUs.

| Encoder | niklas, 1 CPU | niklas, 4 CPUs | crowd, 1 CPU | crowd, 4 CPUs | sports, 1 CPU | sports, 4 CPUs | Memory per frame |
|---|--:|--:|--:|--:|--:|--:|--:|
| effort 1 | 24.0 | 90.0 | 67.0 | 241.4 | 30.8 | 115.3 | 1.5 MB, 110 allocations |
| effort 3 | 16.2 | 62.8 | 35.7 | 130.0 | 19.6 | 76.5 | 2.0 MB, 126 allocations |
| effort 5 | 8.1 | 31.6 | 15.6 | 43.5 | 12.1 | 46.7 | 2.6 MB, 139 allocations |
| effort 7 | 5.9 | 22.9 | 11.7 | 32.6 | 8.7 | 33.9 | 3.1 MB, 150 allocations |
| effort 9 | 3.5 | 13.7 | 6.6 | 18.2 | 4.6 | 18.0 | 3.1 MB, 151 allocations |
| x265 superfast | 29.1 | 98.6 | 80.1 | 217.9 | 52.1 | 165.3 |  |
| x265 medium | 16.1 | 52.7 | 45.5 | 114.2 | 23.5 | 78.8 |  |
| x265 slower | 1.4 | 5.1 | 3.1 | 7.8 | 1.8 | 6.8 |  |
| effort 5, key frames | 6.3 | 24.6 | 11.7 | 45.8 | 7.7 | 30.6 | 2.5 MB, 126 allocations |
| gen2brain/h265 | 1.3 | 3.7 | 2.5 | 6.1 | 1.7 | 4.7 | 2.7 MB, 13973 allocations |

## VP8 decoding

Frames per second. Streams are from vpxenc in two passes.

| Stream | CPUs | notnil/vid | gen2brain/vpx | thesyncim/govpx | FFmpeg |
|---|--:|--:|--:|--:|--:|
| niklas | 1 | **275** | 286 | 223 | 375 |
| niklas | 4 | **889** | 972 | 300 | 845 |
| crowd | 1 | **1079** | 1123 | 868 | 1333 |
| crowd | 4 | **2712** | 2932 | 1014 | 2326 |
| sports1080 | 1 | **147** | 153 | 119 | 231 |
| sports1080 | 4 | **484** | 511 | 165 | 536 |

Memory for decoding a whole stream on 4 CPUs: megabytes allocated, and number of allocations.

| Stream | notnil/vid | gen2brain/vpx | thesyncim/govpx |
|---|--:|--:|--:|
| niklas | **9 MB, 589** | 14 MB, 719 | 10 MB, 104 |
| crowd | **3 MB, 849** | 5 MB, 1091 | 3 MB, 153 |
| sports1080 | **20 MB, 840** | 29 MB, 1049 | 22 MB, 151 |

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
| effort 1 | 31.5 | 84.3 | 95.7 | 188.0 | 44.4 | 96.3 | 1.0 MB, 112 allocations |
| effort 3 | 20.0 | 57.7 | 61.3 | 141.2 | 27.1 | 77.3 | 1.4 MB, 209 allocations |
| effort 5 | 9.9 | 32.1 | 28.5 | 82.8 | 12.8 | 42.3 | 1.8 MB, 212 allocations |
| effort 7 | 6.9 | 23.2 | 19.7 | 60.5 | 8.6 | 29.7 | 2.1 MB, 216 allocations |
| effort 9 | 5.7 | 19.4 | 15.5 | 48.1 | 6.9 | 24.2 | 2.4 MB, 218 allocations |
| vpxenc cpu-used 4 | 34.7 | 43.9 | 97.1 | 143.4 | 42.9 | 54.6 |  |
| vpxenc cpu-used 1 | 12.3 | 27.2 | 20.5 | 56.6 | 14.6 | 33.2 |  |
| vpxenc cpu-used 0 | 9.9 | 23.7 | 12.8 | 38.7 | 10.8 | 26.8 |  |
| gen2brain/vpx | 12.7 | 12.7 | 30.5 | 30.7 | 16.6 | 16.4 | 0.3 MB, 5 allocations |
| thesyncim/govpx, cpu-used 1 | 4.4 | 10.4 | 7.1 | 20.5 | 5.2 | 12.2 | 1.2 MB, 3 allocations |
| thesyncim/govpx, cpu-used 4 | 14.8 | 19.2 | 41.7 | 62.7 | 17.1 | 21.7 | 1.2 MB, 3 allocations |

## VP9 decoding

Frames per second. Streams are from vpxenc in two passes at 8 bits, and `crowd10` at 10 bits.

| Stream | CPUs | notnil/vid | gen2brain/vpx | thesyncim/govpx | FFmpeg |
|---|--:|--:|--:|--:|--:|
| niklas | 1 | 250 | 167 | 162 | 400 |
| niklas | 4 | 729 | 380 | 294 | 800 |
| crowd | 1 | 313 | 240 | 225 | 446 |
| crowd | 4 | 850 | 392 | 353 | 690 |
| sports1080 | 1 | 135 | 83 | 80 | 226 |
| sports1080 | 4 | 416 | 204 | 155 | 495 |
| crowd10 | 1 | 246 | 74 | 81 | 410 |
| crowd10 | 4 | 641 | 132 | 136 | 654 |

Memory for decoding a whole stream on 4 CPUs: megabytes allocated, and number of allocations.

| Stream | notnil/vid | gen2brain/vpx | thesyncim/govpx |
|---|--:|--:|--:|
| niklas | **23 MB, 1823** | 81 MB, 532806 | 10 MB, 153 |
| crowd | **12 MB, 2288** | 107 MB, 618893 | 3 MB, 187 |
| sports1080 | **47 MB, 2634** | 200 MB, 1396958 | 21 MB, 188 |
| crowd10 | **22 MB, 2320** | 137 MB, 519182 | 6 MB, 187 |

## VP9 encoding

How much larger files are than those of vpxenc with `--good --cpu-used=1`, on average at equal quality (BD rate). vpxenc makes two passes at a constant quality, with alternate references from 25 frames ahead. Less is better. govpx makes two passes too. It runs with cpu-used 2, as version 0.5.3 made damaged streams of the clip sports with cpu-used 1. gen2brain/vpx only decodes VP9.

| Encoder | niklas PSNR | niklas SSIM | crowd PSNR | crowd SSIM | sports PSNR | sports SSIM |
|---|--:|--:|--:|--:|--:|--:|
| effort 1 | **+68.8%** | **+90.1%** | **+22.8%** | **+26.9%** | **+27.3%** | **+16.8%** |
| effort 2 | **+30.4%** | **+33.5%** | -0.7% | **+4.0%** | **+10.2%** | **+1.4%** |
| effort 3 | **+18.8%** | **+15.9%** | -3.3% | -1.1% | **+2.5%** | -7.2% |
| effort 5 | **+6.0%** | **+1.6%** | -8.1% | -4.5% | -3.7% | -12.6% |
| effort 7 | **+5.9%** | **+1.0%** | -9.2% | -5.0% | -2.9% | -11.5% |
| effort 9 | **+5.2%** | **+0.3%** | -9.3% | -5.2% | -3.3% | -11.8% |
| vpxenc cpu-used 4 | +20.8% | +20.5% | +13.6% | +12.0% | +24.4% | +26.2% |
| vpxenc cpu-used 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| thesyncim/govpx, cpu-used 2 | +175.3% | +469.2% | +52.5% | +116.3% | +76.1% | +149.4% |
| thesyncim/govpx, cpu-used 4 | +316.5% | n/a | +53.4% | +118.0% | +81.1% | +157.0% |

Speed in frames per second at quality 30, and what each frame allocates on 4 CPUs.

| Encoder | niklas, 1 CPU | niklas, 4 CPUs | crowd, 1 CPU | crowd, 4 CPUs | sports, 1 CPU | sports, 4 CPUs | Memory per frame |
|---|--:|--:|--:|--:|--:|--:|--:|
| effort 1 | 18.0 | 50.7 | 37.5 | 86.8 | 23.8 | 63.3 | 1.9 MB, 183 allocations |
| effort 2 | 12.8 | 37.2 | 21.6 | 53.6 | 16.1 | 44.0 | 1.9 MB, 181 allocations |
| effort 3 | 6.5 | 19.6 | 12.3 | 30.5 | 8.3 | 24.4 | 2.1 MB, 183 allocations |
| effort 5 | 3.1 | 9.8 | 5.3 | 14.0 | 4.5 | 13.6 | 2.6 MB, 188 allocations |
| effort 7 | 1.7 | 5.5 | 3.3 | 9.0 | 2.6 | 8.3 | 2.8 MB, 191 allocations |
| effort 9 | 1.2 | 4.1 | 2.4 | 6.4 | 1.9 | 6.2 | 3.1 MB, 194 allocations |
| vpxenc cpu-used 4 | 5.5 | 13.7 | 13.3 | 34.7 | 7.7 | 18.3 |  |
| vpxenc cpu-used 1 | 2.6 | 7.0 | 4.1 | 12.5 | 2.9 | 7.8 |  |
| thesyncim/govpx, cpu-used 2 | 2.3 | 5.0 | 3.5 | 6.1 | 2.8 | 4.2 | 3.7 MB, 13 allocations |
| thesyncim/govpx, cpu-used 4 | 14.3 | 25.3 | 4.1 | 7.1 | 3.6 | 5.6 | 3.7 MB, 13 allocations |

## AV1 decoding

Frames per second. Streams are from aomenc in two passes at 8 bits, and `crowd10` at 10 bits.

| Stream | CPUs | notnil/vid | gen2brain/gav1d | FFmpeg |
|---|--:|--:|--:|--:|
| niklas | 1 | 165 | 148 | 351 |
| niklas | 4 | 395 | 218 | 600 |
| crowd | 1 | 223 | 212 | 439 |
| crowd | 4 | 379 | 285 | 585 |
| sports1080 | 1 | 68 | 60 | 193 |
| sports1080 | 4 | 209 | 95 | 411 |
| crowd10 | 1 | 169 | 74 | 329 |
| crowd10 | 4 | 410 | 102 | 446 |

Memory for decoding a whole stream on 4 CPUs: megabytes allocated, and number of allocations.

| Stream | notnil/vid | gen2brain/gav1d |
|---|--:|--:|
| niklas | 26 MB, 1836 | 64 MB, 2257 |
| crowd | 14 MB, 2464 | 36 MB, 3618 |
| sports1080 | **55 MB, 15119** | 123 MB, 3203 |
| crowd10 | 23 MB, 3047 | 54 MB, 3560 |

## AV1 encoding

How much larger files are than those of aomenc 3.8 with `--good --cpu-used=6`, on average at equal quality (BD rate). aomenc makes two passes at a constant quality, and SVT-AV1 1.7 one, with `tune=1`. Less is better. gen2brain/gav1d makes key frames only, here with speed 4 of 0 to 10. For it there is a line for this library with key frames only as well. Efforts 8 and 9 take longer than 7 and save about 1%.

| Encoder | niklas PSNR | niklas SSIM | crowd PSNR | crowd SSIM | sports PSNR | sports SSIM |
|---|--:|--:|--:|--:|--:|--:|
| effort 1 | **+129.6%** | **+126.9%** | **+49.0%** | **+22.1%** | **+52.5%** | **+29.3%** |
| effort 2 | **+61.4%** | **+42.7%** | **+16.9%** | -1.7% | **+26.5%** | **+7.7%** |
| effort 3 | **+44.3%** | **+25.3%** | **+11.7%** | -8.7% | **+14.8%** | -2.8% |
| effort 5 | **+18.7%** | **+8.5%** | **+1.4%** | -13.1% | **+6.1%** | -8.6% |
| effort 7 | **+13.7%** | **+4.7%** | -5.1% | -18.6% | **+5.0%** | -8.9% |
| aomenc cpu-used 6 | 0 | 0 | 0 | 0 | 0 | 0 |
| aomenc cpu-used 4 | -10.9% | -15.1% | -8.9% | -8.3% | -22.4% | -24.0% |
| SVT-AV1 preset 10 | +56.7% | +66.3% | +9.8% | +1.6% | +23.9% | +15.0% |
| SVT-AV1 preset 8 | +30.8% | +30.3% | +3.4% | -2.5% | +7.0% | -3.3% |
| SVT-AV1 preset 5 | +2.0% | +0.5% | -8.4% | -13.9% | -17.0% | -27.7% |
| effort 5, key frames | **+458.4%** | **+511.6%** | **+279.7%** | **+321.1%** | **+491.7%** | **+486.0%** |
| gen2brain/gav1d | +540.3% | +666.5% | +297.1% | +365.4% | +548.7% | +615.5% |

Speed in frames per second at quality 30, and what each frame allocates on 4 CPUs.

| Encoder | niklas, 1 CPU | niklas, 4 CPUs | crowd, 1 CPU | crowd, 4 CPUs | sports, 1 CPU | sports, 4 CPUs | Memory per frame |
|---|--:|--:|--:|--:|--:|--:|--:|
| effort 1 | 16.1 | 42.0 | 35.5 | 71.2 | 20.5 | 48.8 | 2.1 MB, 2985 allocations |
| effort 2 | 9.9 | 26.2 | 17.5 | 37.3 | 11.7 | 28.1 | 2.2 MB, 5136 allocations |
| effort 3 | 4.8 | 12.9 | 8.3 | 17.9 | 5.7 | 14.5 | 2.5 MB, 7680 allocations |
| effort 5 | 1.9 | 5.6 | 3.3 | 7.4 | 2.6 | 6.9 | 3.1 MB, 11810 allocations |
| effort 7 | 0.4 | 1.2 | 0.7 | 1.5 | 0.5 | 1.4 | 4.0 MB, 26831 allocations |
| aomenc cpu-used 6 | 2.1 | 5.8 | 8.3 | 17.9 | 6.0 | 16.0 |  |
| aomenc cpu-used 4 | 1.0 | 2.0 | 1.8 | 3.7 | 2.0 | 3.8 |  |
| SVT-AV1 preset 10 | 29.8 | 75.7 | 32.3 | 86.5 | 36.1 | 97.9 |  |
| SVT-AV1 preset 8 | 16.3 | 46.9 | 22.0 | 61.1 | 20.9 | 60.5 |  |
| SVT-AV1 preset 5 | 3.0 | 8.7 | 4.3 | 13.7 | 4.2 | 12.5 |  |
| effort 5, key frames | 1.5 | 4.7 | 2.9 | 7.7 | 1.9 | 5.8 | 4.1 MB, 46609 allocations |
| gen2brain/gav1d | 2.5 | 2.5 | 6.5 | 6.5 | 3.4 | 3.4 | 2.3 MB, 48 allocations |
