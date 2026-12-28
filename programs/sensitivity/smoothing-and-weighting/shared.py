"""What the programs of this folder have in common. See protocol.zh-CN.md.
EXPERIMENTS: folder of the earlier experiments; DATA: exported recordings and stored scores; OUT: results; STATUS: file for progress lines; FAKE=1: made-up data, never the real ones."""
import os, json, time, hashlib, importlib.util
import numpy as np
from pathlib import Path
from scipy.stats import t as student

HERE = Path(__file__).resolve().parent
E, OUT, DATA = (Path(os.environ.get(k, d)) for k, d in (('EXPERIMENTS', HERE.parent), ('OUT', HERE), ('DATA', HERE / 'data')))
FAKE = bool(os.environ.get('FAKE'))
EARLIER = json.loads((HERE / 'earlier.json').read_text())          # files of earlier experiments and their checksums


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def earlier(name):
    """A file of an earlier experiment, only if it is unchanged."""
    f = E / name; assert EARLIER[name] == sha(f), f'{name} differs from the known one'; return f


def module(name):
    f = earlier(name); s = importlib.util.spec_from_file_location(f'{f.parent.name}_{f.stem}'.replace('-', '_'), f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def say(text):
    print(text, flush=True)
    if os.environ.get('STATUS'):
        with open(os.environ['STATUS'], 'a') as h: h.write(time.strftime('%H:%M:%S ') + 'P2 补充：' + text + '\n')


def locked():
    """Real data are used only with the locked programs."""
    if FAKE: return
    for f, h in json.loads((HERE / 'lock.json').read_text())['sha256'].items(): assert sha(HERE / f) == h, f'{f} differs from the locked one'


def point(x):
    """Mean over people and its pointwise 95% t interval, and the number of people above zero."""
    x = np.asarray(x, float); h = student.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5; return dict(mean=float(x.mean()), lo=float(x.mean() - h), hi=float(x.mean() + h), above=int((x > 0).sum()), people=len(x))


def save(name, x): (OUT / name).write_text(json.dumps(x, indent=1))
