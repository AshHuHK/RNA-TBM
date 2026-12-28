"""Validate completed cases without reading any reference structures. Resume until final decisions are immutable."""
from common import *
guard()
from freeze_routes import main
assert active()
sys.argv=[sys.argv[0],'--available']
n=0
while active():
 count=len(list(Path('routeB_val39_preds').glob('*/done.json')))
 if count>n:
  main()
  n=count
  log('audited',n)
 if n==39 and Path('VAL_PRED.sha256').exists():
  time.sleep(2);sys.argv.pop();main();break
 time.sleep(12)
