"""Runs the benchmarks and prints BENCHMARKS.md.

Usage: python3 report.py DIR, where DIR has NAME.y4m and NAME.264 files. Needs
FFmpeg with libx264.
"""
import json, math, os, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

DIR = os.path.abspath(sys.argv[1])
CLIPS = [('niklas', '1280x720, 60 frames'), ('crowd', '640x360, 100 frames'), ('sports', '1080x608, 90 frames')]
STREAMS = ['niklas', 'niklas-base', 'crowd', 'sports1080']
TMP = tempfile.mkdtemp()
BENCH = os.path.join(TMP, 'bench')
TEST = os.path.join(TMP, 'test')
QS = [20, 25, 30, 35]


def sh(cmd, **env):
    r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, **{k: str(v) for k, v in env.items()}})
    if r.returncode:
        sys.exit(f'{cmd}: {r.stderr[-2000:]}')
    return r.stdout + r.stderr


def quality(clip, path):
    o = sh(['ffmpeg', '-hide_banner', '-threads', '1', '-i', path, '-i', f'{DIR}/{clip}.y4m', '-lavfi',
            '[0:v]split[a][b];[1:v]split[c][d];[a][c]psnr;[b][d]ssim', '-f', 'null', '-'])
    return float(re.search(r'average:([\d.]+)', o)[1]), float(re.search(r'All:[\d.]+ \(([\d.]+)\)', o)[1])


def encode(name, clip, q, limit=None):
    """Returns the size, PSNR and SSIM."""
    out = os.path.join(TMP, re.sub(r'\W', '_', f'{name}{clip}{q}') + '.264')
    src = f'{DIR}/{clip}.y4m'
    if name.startswith('x264'):
        sh(['ffmpeg', '-v', 'error', '-y', '-i', src, '-c:v', 'libx264', '-threads', '1', '-preset', name.split()[1],
            '-tune', 'ssim', '-crf', str(q), out])
    elif name.startswith('go.264'):
        sh([BENCH, '-lib', 'oops1', '-q', str(q), src, out])
    else:
        sh([BENCH, '-w', '1', '-e', name.split()[-1], '-q', str(q), src, out])
    r = (os.path.getsize(out), *quality(clip, out))
    os.unlink(out)
    return r


def bd(ref, other, k):
    """Average difference in size at equal quality, in percent."""
    a, b = (sorted((x[k], math.log(x[0])) for x in s) for s in (ref, other))
    lo, hi = max(a[0][0], b[0][0]), min(a[-1][0], b[-1][0])
    if hi <= lo:
        return math.nan

    def at(p, v):
        for (x0, y0), (x1, y1) in zip(p, p[1:]):
            if v <= x1 + 1e-9:
                return y0 + (y1 - y0) * (v - x0) / (x1 - x0)
        return p[-1][1]
    n = 50
    return 100 * math.expm1(sum(at(b, v) - at(a, v) for v in (lo + (hi - lo) * i / n for i in range(n + 1))) / (n + 1))


def ffspeed(args, frames):
    t = float(re.search(r'rtime=([\d.]+)', sh(['ffmpeg', '-hide_banner', '-benchmark', *args, '-f', 'null', '-']))[1])
    return frames / t


def frames(clip):
    return int(re.search(r'(\d+) frames', dict(CLIPS).get(clip.split('-')[0].replace('1080', ''), ''))[1])


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    os.chdir(here)
    os.environ.setdefault('GOEXPERIMENT', 'simd')
    sh(['go', 'build', '-o', BENCH, '.'])
    sh(['go', 'test', '-c', '-o', TEST, '.'])
    p = print
    p('# Benchmarks\n')
    cpu = re.search(r'model name\s*: (.*)', open('/proc/cpuinfo').read())
    p(f'Made by `bench/report.py` with {sh(["go", "version"]).split()[2]} and `GOEXPERIMENT=simd` on {os.cpu_count()} threads of a '
      f'virtual machine ({cpu[1] if cpu else "unknown"}). FFmpeg and x264 are C and assembly and are here as a reference.\n')
    p('Losses are in **bold**: where another Go library, or x264 at the setting it is compared with, does better.\n')

    p('## H.264 decoding\n')
    p('Frames per second. Streams are from x264: High profile with CABAC and B frames, and `base` for the Baseline profile.\n')
    p('| Stream | CPUs | notnil/vid | gen2brain/h264 | oops1/go.264 | thesyncim/goh264 | FFmpeg |\n|---|--:|--:|--:|--:|--:|--:|')
    memory = {}
    for s in STREAMS:
        path = f'{DIR}/{s}.264'
        for n in (1, 4):
            o = sh([TEST, '-test.run', '^$', '-test.bench', 'H264Decode', '-test.benchtime', '2x', '-test.cpu', str(n)], H264_FILE=path)
            v = {m[1]: (float(m[2]), int(m[3]), int(m[4])) for m in re.finditer(r'Decode/(\w+?)(?:-\d+)?\s.*?([\d.]+) frames/s\s+(\d+) B/op\s+(\d+) allocs/op', o)}
            memory[s, n] = v
            best = max(x[0] for x in v.values())
            row = [v[k][0] for k in ('notnil', 'gen2brain', 'oops1', 'thesyncim')]
            cells = [f'{x:.0f}' for x in row]
            if row[0] < best:
                cells[0] = f'**{cells[0]}**'
            ff = ffspeed(['-threads', str(n), '-i', path], frames(s))
            p(f'| {s} | {n} | {" | ".join(cells)} | {ff:.0f} |')
    p('\nMemory for decoding a whole stream on 4 CPUs: megabytes allocated, and number of allocations.\n')
    p('| Stream | notnil/vid | gen2brain/h264 | oops1/go.264 | thesyncim/goh264 |\n|---|--:|--:|--:|--:|')
    for s in STREAMS:
        v = memory[s, 4]
        low = [min(x[i] for x in v.values()) for i in (1, 2)]
        cells = [f'{v[k][1] / 1e6:.0f} MB, {v[k][2]}' for k in ('notnil', 'gen2brain', 'oops1', 'thesyncim')]
        if v['notnil'][1] > low[0] or v['notnil'][2] > low[1]:
            cells[0] = f'**{cells[0]}**'
        p(f'| {s} | {" | ".join(cells)} |')

    names = ['effort 1', 'effort 3', 'effort 5', 'effort 7', 'effort 9', 'x264 superfast', 'x264 medium', 'x264 slower', 'go.264']
    todo = [(n, c, q) for n in names for c, _ in CLIPS for q in QS]
    with ThreadPoolExecutor(os.cpu_count()) as ex:
        done = dict(zip(todo, ex.map(lambda a: encode(*a), todo)))
    p('\n## H.264 encoding\n')
    p('How much larger files are than those of x264 with the preset medium, on average at equal quality (BD rate over the '
      'constant rate factors 20 to 35). x264 runs with `-tune ssim`. Less is better. go.264 runs with its defaults plus CABAC and the 8x8 transform; its slower modes took more than a second per frame.\n')
    p('| Encoder | ' + ' | '.join(f'{c} PSNR | {c} SSIM' for c, _ in CLIPS) + ' |\n|---|' + '--:|' * 6)
    for n in names:
        cells = []
        for c, _ in CLIPS:
            ref, got = ([done[k, c, q] for q in QS] for k in ('x264 medium', n))
            for k in (1, 2):
                d = bd(ref, got, k)
                t = f'{d:+.1f}%' if n != 'x264 medium' else '0'
                cells.append(f'**{t}**' if n.startswith('effort') and d > 0 else t)
        p(f'| {n} | {" | ".join(cells)} |')
    p('\nSpeed in frames per second at a constant rate factor of 25, and what each frame allocates on 4 CPUs.\n')
    p('| Encoder | ' + ' | '.join(f'{c}, 1 CPU | {c}, 4 CPUs' for c, _ in CLIPS) + ' | Memory per frame |\n|---|' + '--:|' * 7)
    for n in names:
        cells, mem = [], ''
        for c, _ in CLIPS:
            for w in (1, 4):
                src = f'{DIR}/{c}.y4m'
                if n.startswith('x264'):
                    cells.append(f'{ffspeed(["-threads", "1", "-i", src, "-c:v", "libx264", "-threads", str(w), "-preset", n.split()[1], "-crf", "25"], frames(c)):.0f}')
                    continue
                arg = ['-lib', 'oops1'] if n == 'go.264' else ['-w', str(w), '-e', n.split()[1]]
                m = re.search(r'([\d.]+) fps [\d.]+ kbps (\d+) allocs (\d+) bytes', sh([BENCH, *arg, '-q', '25', src, '/dev/null'], GOMAXPROCS=w))
                cells.append(f'{float(m[1]):.1f}')
                if c == CLIPS[0][0]:
                    mem = f'{int(m[3]) / 1e6:.1f} MB, {m[2]} allocations'
        p(f'| {n} | {" | ".join(cells)} | {mem} |', flush=True)
    p('\nThe clips are ' + ', '.join(f'{c} ({d})' for c, d in CLIPS) + '. They are not part of the repository.')


if __name__ == "__main__":
    main()
