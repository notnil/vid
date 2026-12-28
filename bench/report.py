"""Runs the benchmarks and prints BENCHMARKS.md.

Usage: python3 report.py DIR [CODEC], where DIR has NAME.y4m, NAME.264 and
NAME.265 files. Needs FFmpeg with libx264 and libx265. With a codec, it prints
the sections for that codec only.
"""
import json, math, os, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

DIR = os.path.abspath(sys.argv[1])
CLIPS = [('niklas', '1280x720, 60 frames'), ('crowd', '640x360, 100 frames'), ('sports', '1080x608, 90 frames')]
TMP = tempfile.mkdtemp()
BENCH = os.path.join(TMP, 'bench')
TEST = os.path.join(TMP, 'test')


class H264:
    name, ext, ref = 'H.264', '264', 'x264'
    qs, speed = [20, 25, 30, 35], 25
    streams = ['niklas', 'niklas-base', 'crowd', 'sports1080']
    about = 'High profile with CABAC and B frames, and `base` for the Baseline profile'
    decoders = {'notnil': 'notnil/vid', 'gen2brain': 'gen2brain/h264', 'oops1': 'oops1/go.264', 'thesyncim': 'thesyncim/goh264'}
    encoders = ['effort 1', 'effort 3', 'effort 5', 'effort 7', 'effort 9', 'x264 superfast', 'x264 medium', 'x264 slower', 'go.264']
    other = {'go.264': ['-lib', 'oops1']}
    note = 'go.264 runs with its defaults plus CABAC and the 8x8 transform; its slower modes took more than a second per frame.'

    @staticmethod
    def params(cpus):
        return ['-threads', str(cpus)]


class H265:
    name, ext, ref = 'H.265', '265', 'x265'
    qs, speed = [22, 27, 32, 37], 28
    streams = ['niklas', 'crowd', 'sports1080', 'sports1080-10']
    about = 'the preset medium at 8 bits, and `10` for 10 bits'
    decoders = {'notnil': 'notnil/vid', 'gen2brain': 'gen2brain/h265'}
    encoders = ['effort 1', 'effort 3', 'effort 5', 'effort 7', 'effort 9', 'x265 superfast', 'x265 medium', 'x265 slower', 'effort 5, key frames', 'gen2brain/h265']
    other = {'gen2brain/h265': ['-lib', 'gen2brain'], 'effort 5, key frames': ['-e', '5', '-key', '1']}
    note = ('gen2brain/h265 makes key frames only, here with sample adaptive offsets and one quantizer for all blocks, which favors PSNR. For it there is a line for this library with key frames only as well. '
            'Eyevinn/hi265 is missing, as it decodes and encodes only parts of the format.')

    @staticmethod
    def params(cpus):
        return ['-x265-params', 'log-level=error:' + ('pools=none:frame-threads=1' if cpus == 1 else f'pools={cpus}')]


def sh(cmd, **env):
    r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, **{k: str(v) for k, v in env.items()}})
    if r.returncode:
        sys.exit(f'{cmd}: {r.stderr[-2000:]}')
    return r.stdout + r.stderr


def quality(clip, path):
    o = sh(['ffmpeg', '-hide_banner', '-threads', '1', '-i', path, '-i', f'{DIR}/{clip}.y4m', '-lavfi',
            '[0:v]setpts=N/25/TB,split[a][b];[1:v]setpts=N/25/TB,split[c][d];[a][c]psnr;[b][d]ssim', '-f', 'null', '-'])
    return float(re.search(r'average:([\d.]+)', o)[1]), float(re.search(r'All:[\d.]+ \(([\d.]+)\)', o)[1])


def encode(codec, name, clip, q):
    """Returns the size, PSNR and SSIM."""
    out = os.path.join(TMP, re.sub(r'\W', '_', f'{name}{clip}{q}') + '.264')
    src = f'{DIR}/{clip}.y4m'
    if name.startswith(codec.ref):
        sh(['ffmpeg', '-v', 'error', '-y', '-i', src, '-c:v', 'lib' + codec.ref, *codec.params(1), '-preset', name.split()[1],
            '-tune', 'ssim', '-crf', str(q), out])
    else:
        sh([BENCH, '-codec', 'h' + codec.ext, '-w', '1', *codec.other.get(name, ['-e', name.split()[-1]]), '-q', str(q), src, out])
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
    only = sys.argv[2:]
    if not only:
        print('# Benchmarks\n')
        cpu = re.search(r'model name\s*: (.*)', open('/proc/cpuinfo').read())
        print(f'Made by `bench/report.py` with {sh(["go", "version"]).split()[2]} and `GOEXPERIMENT=simd` on {os.cpu_count()} threads of a '
              f'virtual machine ({cpu[1] if cpu else "unknown"}). FFmpeg, x264 and x265 are C and assembly and are here as a reference.\n')
        print('The clips are ' + ', '.join(f'{c} ({d})' for c, d in CLIPS) + '. They are not part of the repository.\n')
        print('Losses are in **bold**: where another Go library, or the preset medium of x264 or x265, does better.')
    for c in (H264, H265):
        if not only or 'h' + c.ext in only:
            decoding(c)
            encoding(c)


def decoding(codec):
    p = print
    p(f'\n## {codec.name} decoding\n')
    p(f'Frames per second. Streams are from {codec.ref}: {codec.about}.\n')
    libs = codec.decoders
    p('| Stream | CPUs | ' + ' | '.join(libs.values()) + ' | FFmpeg |\n|---|' + '--:|' * (len(libs) + 2))
    memory = {}
    for s in codec.streams:
        path = f'{DIR}/{s}.{codec.ext}'
        for n in (1, 4):
            o = sh([TEST, '-test.run', '^$', '-test.bench', f'H{codec.ext}Decode', '-test.benchtime', '2x', '-test.cpu', str(n)], **{f'H{codec.ext}_FILE': path})
            v = {m[1]: (float(m[2]), int(m[3]), int(m[4])) for m in re.finditer(r'Decode/(\w+?)(?:-\d+)?\s.*?([\d.]+) frames/s\s+(\d+) B/op\s+(\d+) allocs/op', o)}
            memory[s, n] = v
            cells = [f'{v[k][0]:.0f}' for k in libs]
            if v['notnil'][0] < max(x[0] for x in v.values()):
                cells[0] = f'**{cells[0]}**'
            ff = ffspeed(['-threads', str(n), '-i', path], frames(s))
            p(f'| {s} | {n} | {" | ".join(cells)} | {ff:.0f} |', flush=True)
    p('\nMemory for decoding a whole stream on 4 CPUs: megabytes allocated, and number of allocations.\n')
    p('| Stream | ' + ' | '.join(libs.values()) + ' |\n|---|' + '--:|' * len(libs))
    for s in codec.streams:
        v = memory[s, 4]
        low = [min(x[i] for x in v.values()) for i in (1, 2)]
        cells = [f'{v[k][1] / 1e6:.0f} MB, {v[k][2]}' for k in libs]
        if v['notnil'][1] > low[0] or v['notnil'][2] > low[1]:
            cells[0] = f'**{cells[0]}**'
        p(f'| {s} | {" | ".join(cells)} |')


def encoding(codec):
    p = print
    names, qs, medium = codec.encoders, codec.qs, codec.ref + ' medium'
    todo = [(codec, n, c, q) for n in names for c, _ in CLIPS for q in qs]
    with ThreadPoolExecutor(os.cpu_count()) as ex:
        done = dict(zip(todo, ex.map(lambda a: encode(*a), todo)))
    p(f'\n## {codec.name} encoding\n')
    p(f'How much larger files are than those of {codec.ref} with the preset medium, on average at equal quality (BD rate over the '
      f'constant rate factors {qs[0]} to {qs[-1]}). {codec.ref} runs with `-tune ssim`. Less is better. {codec.note}\n')
    p('| Encoder | ' + ' | '.join(f'{c} PSNR | {c} SSIM' for c, _ in CLIPS) + ' |\n|---|' + '--:|' * 6)
    for n in names:
        cells = []
        for c, _ in CLIPS:
            ref, got = ([done[codec, k, c, q] for q in qs] for k in (medium, n))
            for k in (1, 2):
                d = bd(ref, got, k)
                t = '0' if n == medium else f'{d:+.1f}%' if d == d else 'n/a'
                cells.append(f'**{t}**' if n.startswith('effort') and d > 0 else t)
        p(f'| {n} | {" | ".join(cells)} |')
    p(f'\nSpeed in frames per second at a constant rate factor of {codec.speed}, and what each frame allocates on 4 CPUs.\n')
    p('| Encoder | ' + ' | '.join(f'{c}, 1 CPU | {c}, 4 CPUs' for c, _ in CLIPS) + ' | Memory per frame |\n|---|' + '--:|' * 7)
    for n in names:
        cells, mem = [], ''
        for c, _ in CLIPS:
            for w in (1, 4):
                src = f'{DIR}/{c}.y4m'
                if n.startswith(codec.ref):
                    cells.append(f'{ffspeed(["-threads", "1", "-i", src, "-c:v", "lib" + codec.ref, *codec.params(w), "-preset", n.split()[1], "-crf", str(codec.speed)], frames(c)):.0f}')
                    continue
                arg = codec.other.get(n) or ['-e', n.split()[1]]
                m = re.search(r'([\d.]+) fps [\d.]+ kbps (\d+) allocs (\d+) bytes', sh([BENCH, '-codec', 'h' + codec.ext, '-w', str(w), *arg, '-q', str(codec.speed), src, '/dev/null'], GOMAXPROCS=w))
                cells.append(f'{float(m[1]):.1f}')
                if c == CLIPS[0][0]:
                    mem = f'{int(m[3]) / 1e6:.1f} MB, {m[2]} allocations'
        p(f'| {n} | {" | ".join(cells)} | {mem} |', flush=True)


if __name__ == "__main__":
    main()
