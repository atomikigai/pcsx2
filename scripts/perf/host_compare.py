# usage: run.py <pcsx2|studio> <igpu|dgpu> [studio-binary]  (host KDE Wayland, 2 cores, 4 GiB)
import csv, math, os, re, statistics, subprocess as sp, sys, tempfile, time
from pathlib import Path
kind, gpu = sys.argv[1], sys.argv[2]
studio = sys.argv[3] if len(sys.argv) > 3 else None
art = Path(os.environ['CORTANA_ROOT']) / '.local/artifacts'
iso = art / 'pcsx2-nfsmw.pr4JgPWG' / 'nfsmw.iso'
os.makedirs(os.environ.get('PERF_OUT', '/tmp/ps2-perf'), exist_ok=True)
run = Path(tempfile.mkdtemp(prefix=f'{kind}-{gpu}-', dir=os.environ.get('PERF_OUT', '/tmp/ps2-perf')))
env = dict(os.environ, WAYLAND_DISPLAY='wayland-1', XDG_RUNTIME_DIR='/run/user/1000', MANGOHUD='1',
           VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/%s_icd.json' % ('intel' if gpu == 'igpu' else 'nvidia'))
env['MANGOHUD_CONFIG'] = ('fps,frametime,position=top-left,font_size=20,log_interval=0,'
                          f'log_duration=7,autostart_log=4,output_folder={run}')
if kind == 'pcsx2':
    cfg = Path(os.environ.get('PCSX2_CONFIGS', '/tmp/ps2-perf/ref')) / ('config-igpu' if gpu == 'igpu' else 'config-rtx')
    env.update(XDG_CONFIG_HOME=str(cfg), QT_QPA_PLATFORM='wayland')
    cmd = [str(art / 'pcsx2-bios-av.BaAG6gQk/pcsx2-reference.AppImage'), '-fastboot', '-fullscreen', '-unlimited',
           '-statefile', str(art / 'pcsx2-lexus-10ms.kX6ycjAq/garaje-pcsx2.p2s'), '--', str(iso)]
else:
    env['PS2_STUDIO_PERF_LOG'] = '1'
    if os.environ.get('STUDIO_VSYNC', '0') == '0':
        env['GPUI_PRESENT_UNTHROTTLED'] = '1'
    bios = next(Path('/run/media/jostick').glob('*/PS2/bios/SCPH-70004_BIOS_V12_PAL_200.bin'))
    cmd = [studio, '--bios', str(bios), '--iso', str(iso), '--load-state', str(art / 'pcsx2-nfsmw.pr4JgPWG/e2e-garage.ps2s'),
           '--fullscreen', '--gpu', gpu, '--output-res', '1440x1080', '--target-fps', 'max', '--scale', '3', '--smooth-3d-textures']
cmd = ['systemd-run', '--user', '--scope', '-q', '-p', 'MemoryMax=4G', 'taskset', '-c', '4,6'] + cmd
with (run / 'app.log').open('w') as out:
    p = sp.Popen(cmd, stdout=out, stderr=sp.STDOUT, env=env)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 25 and not any(run.glob('*_summary.csv')):
        time.sleep(0.25)
    if kind == 'pcsx2':
        sp.run(['spectacle', '-b', '-n', '-f', '-o', str(run / 'screen.png')], env=env, stdout=sp.DEVNULL, stderr=sp.DEVNULL, timeout=10)
    p.terminate()
    try: p.wait(timeout=3)
    except sp.TimeoutExpired: p.kill(); p.wait()
[sp.run(['pkill', '-x', n], stderr=sp.DEVNULL) for n in ('pcsx2-qt', 'ps2-studio')]
log = next((f for f in run.glob('*.csv') if not f.stem.endswith('_summary')), None)
assert log, f'no MangoHud log {run}'
with log.open(newline='') as d:
    next(d); machine = next(d); frames = list(csv.DictReader(d))
ft = sorted(float(f['frametime']) for f in frames[1:])
secs = (int(frames[-1]['elapsed']) - int(frames[0]['elapsed'])) / 1e9
res = f'present_fps={len(ft)/secs:.2f} p95_ms={ft[math.ceil(.95*len(ft))-1]:.2f} gpu={machine.split(",")[2]}'
if kind == 'studio':
    app = (run / 'app.log').read_text(errors='replace')
    disp = re.findall(r'\[ps2-display\] field=(\d+) images=(\d+) elapsed_ms=([\d.]+)', app)
    w = disp[1:4]
    fields = (int(w[-1][0]) - int(disp[0][0])) * 1000 / sum(float(x[2]) for x in w)
    res += f' emu_fields_s={fields:.2f}'
print(f'[{kind} {gpu}] {res} {run}')
