"""The game-data version (Python side of version.mjs): ECON_VERSION, default act3autochess@V3_1 — every path as before.
Version-bound econ tables live in econ/ for V3_1 and under econ/versions/<tag>/ (same file names) for another version;
the raw data is ECON_DATA_DIR, else <SP_REPO>/data/versions/<slug>."""
import os

BASE_VERSION = 'act3autochess@V3_1'
VERSION = os.environ.get('ECON_VERSION') or BASE_VERSION
IS_BASE = VERSION == BASE_VERSION
SLUG = VERSION.replace('@', '-').lower()                 # act3autochess-v3_1_1
TAG = (VERSION.split('@')[1] if '@' in VERSION else VERSION).lower()   # v3_1_1
ECON = os.path.dirname(os.path.abspath(__file__))
ROOT = ECON if IS_BASE else os.path.join(ECON, 'versions', TAG)
REPO = os.environ.get('SP_REPO', os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../third_party/Stronghold-Protocol')))


def econ_path(name):
    """a version-bound econ table, name relative to econ/ ('full/vocab.json'); another version's table must exist"""
    p = os.path.join(ROOT, name)
    if not IS_BASE and not os.path.exists(p):
        raise FileNotFoundError(f'ECON_VERSION {VERSION}: missing {p} (node econ/versions/build_version.mjs {VERSION})')
    return p


def data_dir():
    """the version's raw game data (Stronghold-Protocol build-data output)"""
    return os.environ.get('ECON_DATA_DIR') or f'{REPO}/data/versions/{SLUG}'
