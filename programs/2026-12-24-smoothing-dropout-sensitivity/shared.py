"""What the programs of this folder have in common. See protocol.zh-CN.md.
EXPERIMENTS: folder of the earlier experiments; DATA: exported recordings and stored scores; OUT: results; STATUS: file for progress lines; FAKE=1: made-up data, never the real ones."""
import os, json, time, hashlib, importlib.util
import numpy as np
from pathlib import Path
from scipy.stats import t as student

HERE = Path(__file__).resolve().parent
E, OUT, DATA = (Path(os.environ.get(k, d)) for k, d in (('EXPERIMENTS', HERE.parent), ('OUT', HERE), ('DATA', HERE / 'data')))
FAKE = bool(os.environ.get('FAKE'))
EARLIER = {'2026-12-24-overlapping-windows/overlap.py': '2a0df73080ec9faec2696d13eb16029a21752448f0c10cbac56954f78f84eb8d',
           '2026-12-24-overlapping-windows/observed.npz': '5b6bc2d8607400625cbed9d9422881cbd5449209f7b83f5250f67ddde8c3cf52',
           '2026-12-24-overlapping-windows/decoded.json': '805a4a3d1caaf647abee4eef4041d68efe75365e3dc94e57f2db62c18b462f5f',
           '2026-12-22-earsaad-joint-tuning/run.py': '6c42a17793d70ea1177592cd75e4fbe5f954708b21611825ad51a733fe460219',
           '2026-12-22-earsaad-joint-tuning/scores.npz': 'a3bceac9840123405f2d9b3b3133d479f38b07c792bfd170e6628526224e87f4',
           '2026-12-22-bci2a-joint-tuning/run.py': '8efd9b1038d6359e09b8d7a369f4ccbe1b52ad2699b377bff32dd964c766e58a',
           '2026-12-22-bci2a-joint-tuning/scores.npz': 'f6c9e7431dc2c2666f2f32c07ec0f887d9cd3085b4b7eb652c841ae920958b76',
           '2026-12-23-new-listeners/listeners.py': '2b1fefaebe7ef050e2ca4f79c97c2546561f3233c558bd182ab9c01328ebb279',
           '2026-12-23-new-listeners/scores.npz': 'e85244f7a6793aaa5d51ea6a251093ba82180f4b08323de7df84749d3888df18',
           '2026-12-23-new-listeners/swaps.npz': 'eace8b38edfa7a179538a480781d21c517c162c58251977f402574efe9bd4d5d',
           '2026-12-23-learned-weights-worst-swap/run.py': 'cc81f36ac2bb914f9a83a3d0c97b171b8832fe414ee9b8bec1e45a57cab3e89f',
           '2026-12-23-learned-weights-worst-swap/weights.npz': 'c6824af6edb27e99e05a72f400c6ef9c6c472bd527d26177ac7450828558531c',
           '2026-12-23-learned-weights-worst-swap/people.csv': '1d9d9efecb8e047f307b8897575205f0b0d1362d24dbc9b4200b9e0e9a0b420e'}


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def earlier(name):
    """A file of an earlier experiment, only if it is unchanged."""
    f = E / name; assert EARLIER[name] in (None, sha(f)), f'{name} differs from the known one'; return f


def module(name):
    f = earlier(name); s = importlib.util.spec_from_file_location(f'{f.parent.name}_{f.stem}'.replace('-', '_'), f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def say(text):
    print(text, flush=True)
    if os.environ.get('STATUS'):
        with open(os.environ['STATUS'], 'a') as h: h.write(time.strftime('%H:%M:%S ') + '四项补充：' + text + '\n')


def locked():
    """Real data are used only with the locked programs."""
    if FAKE: return
    for f, h in json.loads((HERE / 'lock.json').read_text())['sha256'].items(): assert sha(HERE / f) == h, f'{f} differs from the locked one'


def point(x):
    """Mean over people and its pointwise 95% t interval, and the number of people above zero."""
    x = np.asarray(x, float); h = student.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5; return dict(mean=float(x.mean()), lo=float(x.mean() - h), hi=float(x.mean() + h), above=int((x > 0).sum()), people=len(x))


def save(name, x): (OUT / name).write_text(json.dumps(x, indent=1))
