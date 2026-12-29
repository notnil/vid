"""Runs the benchmarks and prints BENCHMARKS.md.

Usage: python3 report.py DIR [CODEC], where DIR has NAME.y4m, NAME.264,
NAME.265, NAME.vp8.ivf, NAME.vp9.ivf and NAME.av1.ivf files. Needs FFmpeg with
libx264, libx265 and libsvtav1, vpxenc and aomenc. With a codec, such as h265 or vp9, it prints the sections
for that codec only.
"""
import math, os, re, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor

DIR = os.path.abspath(sys.argv[1])
CLIPS = [('niklas', '1280x720, 60 frames'), ('crowd', '640x360, 100 frames'), ('sports', '608x1080, 90 frames')]
TMP = tempfile.mkdtemp()
BENCH = os.path.join(TMP, 'bench')
TEST = os.path.join(TMP, 'test')


class Codec:
    @classmethod
    def levels(cls, name):
        """The qualities to encode with."""
        return cls.qs


class Joint(Codec):
    """What the formats of ITU and ISO have in common."""
    @classmethod
    def title(cls):
        return cls.ref + ' medium'

    @classmethod
    def compare(cls):
        return (f'{cls.ref} with the preset medium, on average at equal quality (BD rate over the constant rate factors '
                f'{cls.qs[0]} to {cls.qs[-1]}). {cls.ref} runs with `-tune ssim`')

    @classmethod
    def reference(cls, name, src, out, q, cpus, tune=True):
        return ['ffmpeg', '-v', 'error', '-y', '-threads', '1', '-i', src, '-c:v', 'lib' + cls.ref, *cls.params(cpus), '-preset', name.split()[1],
                *(['-tune', 'ssim'] if tune else []), '-crf', str(q), '-f', 'null' if out == '/dev/null' else cls.muxer, out]


class H264(Joint):
    name, key, ext, ref, muxer = 'H.264', 'h264', '264', 'x264', 'h264'
    qs, speed = [20, 25, 30, 35], 25
    streams = ['niklas', 'niklas-base', 'crowd', 'sports1080']
    about = 'x264: High profile with CABAC and B frames, and `base` for the Baseline profile'
    decoders = {'notnil': 'notnil/vid', 'gen2brain': 'gen2brain/h264', 'oops1': 'oops1/go.264', 'thesyncim': 'thesyncim/goh264'}
    encoders = ['effort 1', 'effort 3', 'effort 5', 'effort 7', 'effort 9', 'x264 superfast', 'x264 medium', 'x264 slower', 'go.264']
    other = {'go.264': ['-lib', 'oops1']}
    note = 'go.264 runs with its defaults plus CABAC and the 8x8 transform; its slower modes took more than a second per frame.'

    @staticmethod
    def params(cpus):
        return ['-threads', str(cpus)]


class H265(Joint):
    name, key, ext, ref, muxer = 'H.265', 'h265', '265', 'x265', 'hevc'
    qs, speed = [22, 27, 32, 37], 28
    streams = ['niklas', 'crowd', 'sports1080', 'sports1080-10']
    about = 'x265: the preset medium at 8 bits, and `10` for 10 bits'
    decoders = {'notnil': 'notnil/vid', 'gen2brain': 'gen2brain/h265'}
    encoders = ['effort 1', 'effort 3', 'effort 5', 'effort 7', 'effort 9', 'x265 superfast', 'x265 medium', 'x265 slower', 'effort 5, key frames', 'gen2brain/h265']
    other = {'gen2brain/h265': ['-lib', 'gen2brain'], 'effort 5, key frames': ['-e', '5', '-key', '1']}
    note = ('gen2brain/h265 makes key frames only, here with sample adaptive offsets and one quantizer for all blocks, which favors PSNR. For it there is a line for this library with key frames only as well. '
            'Eyevinn/hi265 is missing, as it decodes and encodes only parts of the format.')

    @staticmethod
    def params(cpus):
        return ['-x265-params', 'log-level=error:' + ('pools=none:frame-threads=1' if cpus == 1 else f'pools={cpus}')]


class Libvpx(Codec):
    ref, speed = 'vpxenc', 30
    streams = ['niklas', 'crowd', 'sports1080']
    decoders = {'notnil': 'notnil/vid', 'gen2brain': 'gen2brain/vpx', 'thesyncim': 'thesyncim/govpx'}

    @classmethod
    def title(cls):
        return 'vpxenc cpu-used 1'

    @classmethod
    def compare(cls):
        return ('vpxenc with `--good --cpu-used=1`, on average at equal quality (BD rate). vpxenc makes two passes at a constant quality, with '
                'alternate references from 25 frames ahead')

    @classmethod
    def reference(cls, name, src, out, q, cpus, tune=True):
        return ['vpxenc', '--codec=' + cls.key, '--good', '--cpu-used=' + name.split()[-1], '--passes=2', '--auto-alt-ref=1', '--lag-in-frames=25',
                '--arnr-maxframes=7', '--arnr-strength=5', '--end-usage=cq', f'--cq-level={q}', '--target-bitrate=100000', '--kf-max-dist=250',
                f'--threads={cpus}', *cls.options(cpus), '--quiet', '--ivf', '-o', out, src]

    @classmethod
    def levels(cls, name):
        if name.startswith(cls.ref):
            return cls.refqs
        return cls.otherqs.get(name.split('/')[0], cls.qs)


class VP8(Libvpx):
    name, key, ext = 'VP8', 'vp8', 'vp8.ivf'
    qs, refqs = [20, 30, 40, 50], [12, 24, 36, 50]
    about = 'vpxenc in two passes'
    encoders = ['effort 1', 'effort 3', 'effort 5', 'effort 7', 'effort 9', 'vpxenc cpu-used 4', 'vpxenc cpu-used 1', 'vpxenc cpu-used 0',
                'gen2brain/vpx', 'thesyncim/govpx, cpu-used 1', 'thesyncim/govpx, cpu-used 4']
    other = {'gen2brain/vpx': ['-lib', 'gen2brain', '-e', '4'], 'thesyncim/govpx, cpu-used 1': ['-lib', 'govpx-1'], 'thesyncim/govpx, cpu-used 4': ['-lib', 'govpx-4']}
    otherqs, otherspeed = {'gen2brain': [15, 35, 60, 80], 'thesyncim': [18, 26, 34, 42, 50]}, {'gen2brain/vpx': 60}
    note = ('govpx makes two passes too, but without alternate references: with them, version 0.5.3 returned an error or damaged pictures for two of these clips. '
            'gen2brain/vpx refers only to the frame before.')

    @staticmethod
    def options(cpus):
        return ['--tune=ssim', f'--token-parts={2 if cpus > 1 else 0}']


class VP9(Libvpx):
    name, key, ext = 'VP9', 'vp9', 'vp9.ivf'
    qs, refqs = [20, 30, 40, 50], [20, 30, 42, 54]
    streams = ['niklas', 'crowd', 'sports1080', 'crowd10']
    about = 'vpxenc in two passes at 8 bits, and `crowd10` at 10 bits'
    encoders = ['effort 1', 'effort 2', 'effort 3', 'effort 5', 'effort 7', 'effort 9', 'vpxenc cpu-used 4', 'vpxenc cpu-used 1',
                'thesyncim/govpx, cpu-used 2', 'thesyncim/govpx, cpu-used 4']
    other = {'thesyncim/govpx, cpu-used 2': ['-lib', 'govpx-2'], 'thesyncim/govpx, cpu-used 4': ['-lib', 'govpx-4']}
    otherqs, otherspeed = {'thesyncim': [24, 40, 56]}, {}
    note = ('govpx makes two passes too. It runs with cpu-used 2, as version 0.5.3 made damaged streams of the clip sports with cpu-used 1. '
            'gen2brain/vpx only decodes VP9.')

    @staticmethod
    def options(cpus):
        return [f'--row-mt={int(cpus > 1)}', '--tile-columns=2' if cpus > 1 else '--tile-columns=0']


class AV1(Codec):
    name, key, ext, ref = 'AV1', 'av1', 'av1.ivf', ('aomenc', 'SVT-AV1')
    qs, refqs, speed = [20, 30, 40, 50], [24, 34, 44, 55], 30
    streams = ['niklas', 'crowd', 'sports1080', 'crowd10']
    about = 'aomenc in two passes at 8 bits, and `crowd10` at 10 bits'
    decoders = {'notnil': 'notnil/vid', 'gen2brain': 'gen2brain/gav1d'}
    encoders = ['effort 1', 'effort 2', 'effort 3', 'effort 5', 'effort 7', 'aomenc cpu-used 6', 'aomenc cpu-used 4',
                'SVT-AV1 preset 10', 'SVT-AV1 preset 8', 'SVT-AV1 preset 5', 'effort 5, key frames', 'gen2brain/gav1d']
    other = {'gen2brain/gav1d': ['-lib', 'gen2brain', '-e', '4'], 'effort 5, key frames': ['-e', '5', '-key', '1']}
    otherqs, otherspeed = {'gen2brain': [70, 120, 170, 220]}, {'gen2brain/gav1d': 120}
    note = 'gen2brain/gav1d makes key frames only, here with speed 4 of 0 to 10. For it there is a line for this library with key frames only as well. Efforts 8 and 9 take longer than 7 and save about 1%.'

    @classmethod
    def title(cls):
        return 'aomenc cpu-used 6'

    @classmethod
    def compare(cls):
        return ('aomenc 3.8 with `--good --cpu-used=6`, on average at equal quality (BD rate). aomenc makes two passes at a constant quality, '
                'and SVT-AV1 1.7 one, with `tune=1`')

    @classmethod
    def reference(cls, name, src, out, q, cpus, tune=True):
        speed = name.split()[-1]
        if name.startswith('SVT'):
            return ['ffmpeg', '-v', 'error', '-y', '-i', src, '-c:v', 'libsvtav1', '-preset', speed, '-crf', str(q), '-svtav1-params',
                    f'lp={cpus}:tune=1:keyint=250', '-f', 'null' if out == '/dev/null' else 'ivf', out]
        return ['aomenc', '--good', '--cpu-used=' + speed, '--passes=2', '--lag-in-frames=35', '--end-usage=q', f'--cq-level={q}', '--kf-max-dist=250',
                f'--threads={cpus}', f'--row-mt={int(cpus > 1)}', '--disable-warning-prompt', '--quiet', '--ivf', '-o', out, src]

    @classmethod
    def levels(cls, name):
        return cls.refqs if name.startswith(cls.ref) else cls.otherqs.get(name.split('/')[0], cls.qs)


def sh(cmd, **env):
    r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, **{k: str(v) for k, v in env.items()}})
    if r.returncode:
        sys.exit(f'{cmd}: {r.stderr[-2000:]}')
    return r.stdout + r.stderr


def quality(clip, path):
    o = sh(['ffmpeg', '-hide_banner', '-threads', '1', '-i', path, '-i', f'{DIR}/{clip}.y4m', '-lavfi',
            '[0:v]setpts=N/25/TB,split[a][b];[1:v]setpts=N/25/TB,split[c][d];[a][c]psnr;[b][d]ssim', '-fps_mode', 'passthrough', '-f', 'null', '-'])
    return float(re.search(r'average:([\d.]+)', o)[1]), float(re.search(r'All:[\d.]+ \(([\d.]+)\)', o)[1])


def encode(codec, name, clip, q):
    """Returns the size, PSNR and SSIM."""
    out = os.path.join(TMP, re.sub(r'\W', '_', f'{name}{clip}{q}') + '.' + codec.ext)
    src = f'{DIR}/{clip}.y4m'
    if name.startswith(codec.ref):
        sh(codec.reference(name, src, out, q, 1))
    else:
        sh([BENCH, '-codec', codec.key, '-w', '1', *codec.other.get(name, ['-e', name.split()[-1]]), '-q', str(q), src, out])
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
    return int(re.search(r'(\d+) frames', dict(CLIPS).get(re.sub('10(80)?$', '', clip.split('-')[0]), ''))[1])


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
              f'virtual machine ({cpu[1] if cpu else "unknown"}). FFmpeg, x264, x265, vpxenc, aomenc and SVT-AV1 are C and assembly and are here as a reference.\n')
        print('The clips are ' + ', '.join(f'{c} ({d})' for c, d in CLIPS) + '. They are not part of the repository.\n')
        print('Losses are in **bold**: where another Go library, the preset medium of x264 or x265, vpxenc with cpu-used 1, or aomenc with cpu-used 6, does better.')
    for c in (H264, H265, VP8, VP9, AV1):
        if not only or c.key in only:
            decoding(c)
            encoding(c)


def decoding(codec):
    p = print
    p(f'\n## {codec.name} decoding\n')
    p(f'Frames per second. Streams are from {codec.about}.\n')
    libs = codec.decoders
    p('| Stream | CPUs | ' + ' | '.join(libs.values()) + ' | FFmpeg |\n|---|' + '--:|' * (len(libs) + 2))
    memory = {}
    for s in codec.streams:
        path = f'{DIR}/{s}.{codec.ext}'
        for n in (1, 4):
            o = sh([TEST, '-test.run', '^$', '-test.bench', f'{codec.key.upper()}Decode', '-test.benchtime', '2x', '-test.cpu', str(n)], GOMAXPROCS=n, **{f'{codec.key.upper()}_FILE': path})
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
    names, medium = codec.encoders, codec.title()
    todo = [(codec, n, c, q) for n in names for c, _ in CLIPS for q in codec.levels(n)]
    with ThreadPoolExecutor(os.cpu_count()) as ex:
        done = dict(zip(todo, ex.map(lambda a: encode(*a), todo)))
    p(f'\n## {codec.name} encoding\n')
    p(f'How much larger files are than those of {codec.compare()}. Less is better. {codec.note}\n')
    p('| Encoder | ' + ' | '.join(f'{c} PSNR | {c} SSIM' for c, _ in CLIPS) + ' |\n|---|' + '--:|' * 6)
    for n in names:
        cells = []
        for c, _ in CLIPS:
            ref, got = ([done[codec, k, c, q] for q in codec.levels(k)] for k in (medium, n))
            for k in (1, 2):
                d = bd(ref, got, k)
                t = '0' if n == medium else f'{d:+.1f}%' if d == d else 'n/a'
                cells.append(f'**{t}**' if n.startswith('effort') and d > 0 else t)
        p(f'| {n} | {" | ".join(cells)} |')
    p(f'\nSpeed in frames per second at quality {codec.speed}, and what each frame allocates on 4 CPUs.\n')
    p('| Encoder | ' + ' | '.join(f'{c}, 1 CPU | {c}, 4 CPUs' for c, _ in CLIPS) + ' | Memory per frame |\n|---|' + '--:|' * 7)
    for n in names:
        cells, mem = [], ''
        for c, _ in CLIPS:
            for w in (1, 4):
                src = f'{DIR}/{c}.y4m'
                if n.startswith(codec.ref):
                    begin = time.time()
                    sh(codec.reference(n, src, '/dev/null', codec.speed, w, tune=False))
                    v = frames(c) / (time.time() - begin)
                    cells.append(f'{v:.1f}')
                    continue
                arg = codec.other.get(n) or ['-e', n.split()[1]]
                m = re.search(r'([\d.]+) fps [\d.]+ kbps (\d+) allocs (\d+) bytes', sh([BENCH, '-codec', codec.key, '-w', str(w), *arg, '-q', str(getattr(codec, 'otherspeed', {}).get(n, codec.speed)), src, '/dev/null'], GOMAXPROCS=w))
                cells.append(f'{float(m[1]):.1f}')
                if c == CLIPS[0][0]:
                    mem = f'{int(m[3]) / 1e6:.1f} MB, {m[2]} allocations'
        p(f'| {n} | {" | ".join(cells)} | {mem} |', flush=True)


if __name__ == "__main__":
    main()
