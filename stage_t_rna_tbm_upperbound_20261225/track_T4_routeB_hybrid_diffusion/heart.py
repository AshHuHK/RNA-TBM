import subprocess,json,time,sys,os
from pathlib import Path
H=Path.cwd()
def read(p):return json.loads(p.read_bytes())
channel=Path(os.environ["SYNC"])/'codex2'
def healthy():
 d=read(channel/'state.json')
 return d['turn']=='codex'and d['next_section']==155 and d['status']=='ACTIVE'and not Path('HEART_END').exists()
while healthy():
 text='§155 '+Path('STATUS').read_text().strip()+'（接棒 '+str(int(time.time())-int(os.environ['KSTART']))+' 秒）'
 if subprocess.run([sys.executable,str(channel/'turn_sync.py'),'heartbeat','--me','codex','--msg',text]).returncode:break
 for i in range(13):
  time.sleep(5)
  if not healthy():sys.exit(0)
