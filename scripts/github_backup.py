#!/usr/bin/env python3
import os, subprocess, pathlib, datetime, sys, fcntl
ROOT = pathlib.Path(__file__).resolve().parents[1]
os.chdir(ROOT)
os.environ['GIT_TERMINAL_PROMPT'] = '0'
lock = open(ROOT / '.git/backup.lock', 'w')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
def git(*args, capture=False):
    return subprocess.run(['git', *args], check=True, stdout=subprocess.PIPE if capture else None).stdout
large = []
files = []
for base, dirs, names in os.walk(ROOT):
    dirs[:] = [d for d in dirs if d not in {'.git', '__pycache__'}]
    for name in names:
        p = pathlib.Path(base) / name
        rel = p.relative_to(ROOT).as_posix()
        if not p.is_symlink() and p.stat().st_size > 100 * 1024 * 1024:
            large.append(rel)
        else:
            files.append(rel)
ignore = ROOT / '.gitignore'
marker = '# Automatically generated oversized-file exclusions\n'
base = ignore.read_text().split(marker)[0] if ignore.exists() else '.DS_Store\n__pycache__/\n.env\n.env.*\n'
def escape(p):
    return '/' + ''.join('\\'+c if c in '\\*?[]#! ' else c for c in p)
ignore.write_text(base.rstrip() + '\n\n' + marker + ''.join(escape(p)+'\n' for p in sorted(large)))
print(f'Excluded {len(large)} files over 100 MiB.', flush=True)
if '--prepare' in sys.argv:
    sys.exit(0)
# Explicit file paths include nested repository contents without changing its metadata.
ignored = subprocess.run(['git','check-ignore','--no-index','-z','--stdin'], input=b''.join(p.encode()+b'\0' for p in files), stdout=subprocess.PIPE, check=False)
if ignored.returncode not in (0,1):
    raise RuntimeError('Ignore check failed')
skip = set(ignored.stdout.split(b'\0'))
selected = [p for p in files if p.encode() not in skip]
tracked = git('ls-files','-z',capture=True).split(b'\0')
for p in large:
    if p.encode() in tracked:
        git('rm','--cached','--',p)
# update-index avoids representing the embedded repository as a gitlink.
for p in selected:
    git('update-index','--add','--',p)
for p in tracked:
    if p and not os.path.lexists(os.fsdecode(p)):
        git('update-index','--remove','--',os.fsdecode(p))
changed = subprocess.run(['git','diff','--cached','--quiet']).returncode
if changed == 1:
    git('commit','-m','Daily backup ' + datetime.datetime.now().astimezone().isoformat(timespec='seconds'))
elif changed != 0:
    raise RuntimeError('Diff failed')
else:
    print('No changes; no new backup commit.', flush=True)
# Retry any previously committed but unpushed backup as well.
ahead = git('rev-list','--count','origin/main..HEAD',capture=True).strip()
if ahead != b'0':
    git('push','origin','HEAD:main')
