# usage: studio_run.py <studio-binary> <tag> [igpu|dgpu]
import os, re, statistics, subprocess as sp, sys, tempfile, time
from pathlib import Path
root = Path(os.environ['CORTANA_ROOT']) / '.local/artifacts'
studio, tag = sys.argv[1], sys.argv[2]
gpu = sys.argv[3] if len(sys.argv) > 3 else 'igpu'
fixture = root / 'pcsx2-nfsmw.pr4JgPWG'
os.makedirs(os.environ.get('PERF_OUT', '/tmp/ps2-perf'), exist_ok=True)
run = Path(tempfile.mkdtemp(prefix=f'{tag}-', dir=os.environ.get('PERF_OUT', '/tmp/ps2-perf')))
env = os.environ.copy()
env['PS2_STUDIO_PERF_LOG'] = '1'
env['VK_ICD_FILENAMES'] = '/usr/share/vulkan/icd.d/%s_icd.json' % ('intel' if gpu == 'igpu' else 'nvidia')
cmd = [studio, '--bios', env['PS2_BIOS_PAL'], '--iso', str(fixture / 'nfsmw.iso'), '--load-state', str(fixture / 'e2e-garage.ps2s'),
       '--console', '--gpu', gpu, '--output-res', '1440x1080', '--target-fps', 'max', '--scale', '3', '--smooth-3d-textures']
with (run / 'app.log').open('w') as out:
    p = sp.Popen(cmd, stdout=out, stderr=sp.STDOUT, env=env)
    time.sleep(11.5)
    if p.poll() is not None: sys.exit(f'exited early {run}')
    p.terminate()
    try: p.wait(timeout=2)
    except sp.TimeoutExpired: p.kill(); p.wait()
log = (run / 'app.log').read_text(errors='replace')
display = re.findall(r'\[ps2-display\] field=(\d+) images=(\d+) elapsed_ms=([\d.]+)', log)
assert len(display) >= 4, f'Missing metrics: {run}'
w = display[1:4]
img = sum(int(i) for _, i, _ in w) * 1000 / sum(float(ms) for _, _, ms in w)
fields = (int(w[-1][0]) - int(display[0][0])) * 1000 / sum(float(ms) for _, _, ms in w)
emu = re.findall(r'^\[ps2-emu-60hz\].*?tot\(p50=[\d.]+ p95=([\d.]+).*?audio_drop=(\d+) dev=(.*)$', log, re.M)
dev = emu[-1][2] if emu else '?'
p95 = statistics.median(float(x) for x, _, _ in emu[2:8]) if len(emu) > 3 else float('nan')
print(f'PERF_METRIC studio_images_s={img:.2f}')
print(f'PERF_METRIC emu_fields_s={fields:.2f}')
print(f'PERF_METRIC studio_emu_p95_ms={p95:.2f}')
print(f'[{tag}] images/s={img:.2f} fields/s={fields:.2f} p95={p95:.2f} dev={dev.strip()[:40]} {run}')
