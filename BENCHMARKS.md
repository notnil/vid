# Benchmarks

Made by `bench/report.py` with go1.27.5 and `GOEXPERIMENT=simd` on 4 threads of a virtual machine (Intel(R) Xeon(R) Processor). FFmpeg, x264, x265, vpxenc, aomenc and SVT-AV1 are C and assembly and are here as a reference.

The clips are niklas (1280x720, 60 frames), crowd (640x360, 100 frames), sports (608x1080, 90 frames). They are not part of the repository.

Losses are in **bold**: where another Go library, the preset medium of x264 or x265, vpxenc with cpu-used 1, or aomenc with cpu-used 6, does better.

## H.264 decoding

Frames per second. Streams are from x264: High profile with CABAC and B frames, and `base` for the Baseline profile.

| Stream | CPUs | notnil/vid | gen2brain/h264 | oops1/go.264 | thesyncim/goh264 | FFmpeg |
|---|--:|--:|--:|--:|--:|--:|
| niklas | 1 | 186 | 106 | 89 | 107 | 387 |
| niklas | 4 | 517 | 267 | 90 | 108 | 833 |
| niklas-base | 1 | 233 | 114 | 124 | 97 | 513 |
| niklas-base | 4 | 808 | 381 | 131 | 97 | 1132 |
| crowd | 1 | 444 | 258 | 238 | 258 | 763 |
| crowd | 4 | 1073 | 628 | 242 | 261 | 1538 |
| sports1080 | 1 | 85 | 45 | 42 | 39 | 181 |
| sports1080 | 4 | 259 | 126 | 41 | 39 | 457 |

Memory for decoding a whole stream on 4 CPUs: megabytes allocated, and number of allocations.

| Stream | notnil/vid | gen2brain/h264 | oops1/go.264 | thesyncim/goh264 |
|---|--:|--:|--:|--:|
| niklas | **18 MB, 2449** | 31 MB, 757 | 166 MB, 11406 | 224 MB, 2210 |
| niklas-base | **18 MB, 1670** | 26 MB, 621 | 167 MB, 10938 | 226 MB, 2011 |
| crowd | **7 MB, 3824** | 8 MB, 1143 | 81 MB, 4786 | 106 MB, 3574 |
| sports1080 | **40 MB, 3550** | 69 MB, 1051 | 534 MB, 37349 | 744 MB, 3249 |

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
| effort 1 | 33.0 | 118.5 | 85.1 | 205.0 | 35.2 | 135.7 | 1.1 MB, 49 allocations |
| effort 3 | 21.0 | 66.0 | 54.0 | 158.0 | 23.6 | 81.8 | 1.7 MB, 95 allocations |
| effort 5 | 17.3 | 48.5 | 39.1 | 96.2 | 19.0 | 62.6 | 2.4 MB, 107 allocations |
| effort 7 | 8.1 | 26.9 | 17.5 | 46.5 | 9.2 | 32.6 | 2.7 MB, 116 allocations |
| effort 9 | 7.5 | 24.2 | 13.0 | 36.4 | 8.1 | 27.9 | 2.8 MB, 121 allocations |
| x264 superfast | 112.5 | 247.0 | 436.2 | 729.1 | 179.3 | 398.3 |  |
| x264 medium | 27.9 | 55.8 | 80.2 | 181.9 | 40.7 | 98.8 |  |
| x264 slower | 10.5 | 25.0 | 24.8 | 58.9 | 15.2 | 42.6 |  |
| go.264 | 2.0 | 2.0 | 4.6 | 4.6 | 2.4 | 2.4 | 6.2 MB, 50740 allocations |

## H.265 decoding

Frames per second. Streams are from x265: the preset medium at 8 bits, and `10` for 10 bits.

| Stream | CPUs | notnil/vid | gen2brain/h265 | FFmpeg |
|---|--:|--:|--:|--:|
| niklas | 1 | 314 | 80 | 361 |
| niklas | 4 | 691 | 240 | 759 |
| crowd | 1 | 585 | 184 | 735 |
| crowd | 4 | 1041 | 372 | 1010 |
| sports1080 | 1 | 143 | 41 | 165 |
| sports1080 | 4 | 455 | 146 | 479 |
| sports1080-10 | 1 | 97 | 18 | 107 |
| sports1080-10 | 4 | 284 | 67 | 388 |

Memory for decoding a whole stream on 4 CPUs: megabytes allocated, and number of allocations.

| Stream | notnil/vid | gen2brain/h265 |
|---|--:|--:|
| niklas | 14 MB, 1204 | 55 MB, 117486 |
| crowd | 5 MB, 1768 | 44 MB, 38520 |
| sports1080 | 32 MB, 1654 | 116 MB, 391745 |
| sports1080-10 | 51 MB, 1623 | 129 MB, 8255 |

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
| effort 1 | 27.7 | 103.4 | 74.9 | 267.5 | 35.7 | 130.8 | 1.6 MB, 112 allocations |
| effort 3 | 17.9 | 69.5 | 38.5 | 135.8 | 18.6 | 84.6 | 2.0 MB, 126 allocations |
| effort 5 | 9.1 | 35.5 | 16.8 | 46.2 | 13.6 | 52.4 | 2.6 MB, 139 allocations |
| effort 7 | 6.5 | 24.4 | 12.5 | 33.9 | 9.8 | 37.7 | 3.0 MB, 150 allocations |
| effort 9 | 4.0 | 15.8 | 7.3 | 20.1 | 5.3 | 20.9 | 3.1 MB, 151 allocations |
| x265 superfast | 29.0 | 98.6 | 79.6 | 220.1 | 52.1 | 169.0 |  |
| x265 medium | 15.9 | 55.6 | 45.7 | 117.0 | 23.5 | 78.6 |  |
| x265 slower | 1.4 | 5.0 | 3.0 | 7.7 | 1.8 | 6.8 |  |
| effort 5, key frames | 6.4 | 25.1 | 11.7 | 45.6 | 7.9 | 30.8 | 2.5 MB, 126 allocations |
| gen2brain/h265 | 1.3 | 3.5 | 2.5 | 6.0 | 1.7 | 4.6 | 2.7 MB, 13973 allocations |

## VP8 decoding

Frames per second. Streams are from vpxenc in two passes.

| Stream | CPUs | notnil/vid | gen2brain/vpx | thesyncim/govpx | FFmpeg |
|---|--:|--:|--:|--:|--:|
| niklas | 1 | 303 | 284 | 224 | 382 |
| niklas | 4 | **961** | 969 | 292 | 923 |
| crowd | 1 | 1204 | 1116 | 873 | 1370 |
| crowd | 4 | **2762** | 2950 | 1004 | 2439 |
| sports1080 | 1 | 171 | 153 | 119 | 235 |
| sports1080 | 4 | 546 | 513 | 163 | 549 |

Memory for decoding a whole stream on 4 CPUs: megabytes allocated, and number of allocations.

| Stream | notnil/vid | gen2brain/vpx | thesyncim/govpx |
|---|--:|--:|--:|
| niklas | **9 MB, 584** | 14 MB, 722 | 10 MB, 109 |
| crowd | **3 MB, 853** | 5 MB, 1092 | 3 MB, 151 |
| sports1080 | **22 MB, 848** | 29 MB, 1047 | 22 MB, 138 |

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
| niklas | 1 | 296 | 169 | 162 | 400 |
| niklas | 4 | 802 | 375 | 294 | 822 |
| crowd | 1 | 349 | 238 | 224 | 442 |
| crowd | 4 | 899 | 373 | 342 | 671 |
| sports1080 | 1 | 158 | 82 | 78 | 207 |
| sports1080 | 4 | 448 | 196 | 148 | 484 |
| crowd10 | 1 | 250 | 72 | 83 | 405 |
| crowd10 | 4 | 620 | 129 | 136 | 633 |

Memory for decoding a whole stream on 4 CPUs: megabytes allocated, and number of allocations.

| Stream | notnil/vid | gen2brain/vpx | thesyncim/govpx |
|---|--:|--:|--:|
| niklas | **24 MB, 1854** | 81 MB, 532799 | 10 MB, 148 |
| crowd | **14 MB, 2291** | 107 MB, 618900 | 3 MB, 187 |
| sports1080 | **46 MB, 2616** | 199 MB, 1396946 | 21 MB, 189 |
| crowd10 | **22 MB, 2320** | 137 MB, 519180 | 6 MB, 185 |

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
| niklas | 1 | 162 | 150 | 345 |
| niklas | 4 | 397 | 210 | 612 |
| crowd | 1 | 226 | 210 | 442 |
| crowd | 4 | 374 | 278 | 585 |
| sports1080 | 1 | 64 | 57 | 161 |
| sports1080 | 4 | 194 | 89 | 360 |
| crowd10 | 1 | 172 | 74 | 325 |
| crowd10 | 4 | 414 | 101 | 457 |

Memory for decoding a whole stream on 4 CPUs: megabytes allocated, and number of allocations.

| Stream | notnil/vid | gen2brain/gav1d |
|---|--:|--:|
| niklas | 26 MB, 1837 | 63 MB, 2244 |
| crowd | 14 MB, 2458 | 36 MB, 3634 |
| sports1080 | **56 MB, 15119** | 124 MB, 3215 |
| crowd10 | 25 MB, 3072 | 55 MB, 3566 |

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
