"""Surgical knife (dcv/volume_view.py knife_depth, as web/tests/knife.test.ts): one layer a cut on a layered half ball:
scalp, then the bone with its diploe, then (with the brain) what lies on it; the brain stays.
Args like the other tests (app_dir data_dir out_dir); needs no window."""
import sys

sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else ".")
import numpy as np  # noqa: E402
from dcv.volume_view import knife_depth  # noqa: E402

N, C = 40, 20
z, y, x = np.mgrid[:N, :N, :N]
d = np.sqrt((x - C) ** 2 + (y - C) ** 2 + (z - C) ** 2)
# far half air (a real head's far skull is beyond the knife's 30 mm); centre line: scalp z 1-2, bone 3-6 (diploe 4),
# dura 7-8, brain from 9
data = np.where((d >= 20) | (z >= C), -1000, np.where(d >= 18, 40, np.where(d >= 14, np.where((d >= 16) & (d < 17), 150, 1200), 40)))
data = data.astype(np.int16)
brain = (d < 12).astype(np.uint8)
# looking along +z: clip x = 50 (X - 20), clip y = 50 (Y - 20) (display y up), w = Z + 1000
M = np.array([[50, 0, 0, -1000], [0, 50, 0, -1000], [0, 0, 1, 0], [0, 0, 1, 1000]], float)
lasso = np.zeros((100, 100), bool)
lasso[45:55, 45:55] = True
errors = []


def cut(removed, with_brain, to="next"):
    dep = knife_depth(lasso, M, data, (1, 1, 1), removed, brain if with_brain else None, to=to)
    line = (np.arange(N) + 1000) < dep[50, 50]            # the centre line's voxels in front of the depth
    new = line & ~removed[:, C, C].astype(bool)
    removed[:, C, C] |= line
    return int(new.sum())


def check(name, ok):
    print(("ok   " if ok else "FAIL ") + name)
    if not ok:
        errors.append(name)


r = np.zeros(data.shape, np.uint8)
check("scalp goes, its last 1 mm stays on the bone", cut(r, False) > 0 and r[1, C, C] and not r[2, C, C])
check("then the bone with that film and the diploe", cut(r, False) > 0 and r[2:7, C, C].all() and not r[7, C, C])
check("under the bone without the brain: nothing", cut(r, False) == 0)
r = np.zeros(data.shape, np.uint8)
cut(r, True)
cut(r, True)
check("with the brain: the dura goes, 1 mm of it stays", cut(r, True) > 0 and r[7, C, C] and not r[8:, C, C].any())
check("the brain shows: nothing more", cut(r, True) == 0)
r = np.zeros(data.shape, np.uint8)
check("skin only: down to 1 mm over the bone", cut(r, False, "skin") > 0 and r[1, C, C] and not r[2, C, C])
check("skin only again: the bone shows, nothing", cut(r, False, "skin") == 0)
r = np.zeros(data.shape, np.uint8)
check("skin + bone in one cut", cut(r, False, "skull") > 0 and r[1:7, C, C].all() and not r[7, C, C])
r = np.zeros(data.shape, np.uint8)
check("down to the brain needs the brain", cut(r, False, "brain") == 0)
check("down to the brain in one cut", cut(r, True, "brain") > 0 and r[1:8, C, C].all() and not r[8:, C, C].any())
print(f"errors: {len(errors)}")
sys.exit(1 if errors else 0)
