"""Wait for the native prediction lock and own live turn before parallel read-only consumers."""
from common import *
while not Path('PRED3D.sha256').exists():
 assert active()
 time.sleep(2)
time.sleep(1);assert active()
assert len(Path('PRED3D.sha256').read_text().splitlines())>=39*8+2
if sys.argv[1]=='search':os.execv(sys.executable,[sys.executable,'-B','-u','search.py'])
if sys.argv[1]=='ts':os.execvp('bash',['bash','use_local.sh','tsmodel.py'])
raise RuntimeError('invalid subcommand')
