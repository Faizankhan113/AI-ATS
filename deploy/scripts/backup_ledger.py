import argparse
import datetime as dt
import fcntl
import os
from pathlib import Path
import re
import sqlite3
import tempfile
from contextlib import closing

WORKSPACE = Path(__file__).resolve().parents[2] / 'example-data'
LOG_DIR = WORKSPACE / 'ledgers'
DST_DIR = WORKSPACE / 'backups'
KEEP = 14


def backup_all(log_dir=LOG_DIR, dst_dir=DST_DIR, prune=True):
    dst_dir.mkdir(exist_ok=True)
    stamp = dt.datetime.now(dt.UTC).strftime('%Y%m%d-%H%M%S')
    markets = (
        ('ETHUSDT', 'ledger.sqlite', f'ledger-{stamp}.sqlite',
         r'ledger-\d{8}-\d{6}\.sqlite'),
        ('BTCUSDT', 'ledger_BTCUSDT.sqlite', f'ledger-{stamp}-BTCUSDT.sqlite',
         r'ledger-\d{8}-\d{6}-BTCUSDT\.sqlite'),
    )
    with (dst_dir / '.ledger-backup.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        staged = []
        try:
            for _, src_name, dst_name, _ in markets:
                if not (log_dir / src_name).is_file():
                    raise FileNotFoundError(log_dir / src_name)
            for _, _, dst_name, _ in markets:
                if (dst_dir / dst_name).exists():
                    raise FileExistsError(dst_dir / dst_name)
            for symbol, src_name, dst_name, _ in markets:
                src = log_dir / src_name
                fd, name = tempfile.mkstemp(prefix='.ledger-', suffix='.tmp', dir=dst_dir)
                os.close(fd)
                temp = Path(name)
                staged.append((temp, dst_dir / dst_name))
                with closing(sqlite3.connect(src.resolve().as_uri() + '?mode=ro', uri=True)) as s:
                    with closing(sqlite3.connect(temp)) as t:
                        s.backup(t)
                        if t.execute('PRAGMA journal_mode=DELETE').fetchone()[0].lower() != 'delete':
                            raise RuntimeError(f'{symbol}: backup is not a standalone DB')
                        tables = {r[0] for r in t.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                        if not {'positions', 'orders'}.issubset(tables):
                            raise RuntimeError(f'{symbol}: missing ledger tables')
                        if t.execute('PRAGMA quick_check').fetchall() != [('ok',)]:
                            raise RuntimeError(f'{symbol}: backup integrity check failed')
            for temp, dest in staged:
                os.replace(temp, dest)
                print('backup ok:', dest)
            for _, _, _, pattern in markets if prune else ():
                files = sorted(p for p in dst_dir.glob('ledger-*.sqlite')
                               if p.is_file() and re.fullmatch(pattern, p.name))
                for old in files[:-KEEP]:
                    old.unlink()
        finally:
            for temp, _ in staged:
                for suffix in ('', '-journal', '-wal', '-shm'):
                    Path(str(temp) + suffix).unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-prune", action="store_true")
    args = parser.parse_args()
    backup_all(prune=not args.no_prune)
