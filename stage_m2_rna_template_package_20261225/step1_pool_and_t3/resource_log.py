"""Run one stage inside the registered directory and measure its process tree."""
import psutil,time,subprocess,sys,json,os,pathlib
P=pathlib.Path
name=sys.argv[1];t0=time.time();mx=n=cpu=0
assert os.environ['CUDA_VISIBLE_DEVICES']=='0' and os.sched_getaffinity(0)==set(range(32,48))|set(range(96,112))
assert P.cwd()==P(os.environ['E'])
p=subprocess.Popen(sys.argv[2:])
pr=psutil.Process(p.pid)
while p.poll() is None:
 try:
  procs=[pr]+pr.children(recursive=True)
  rss=sum(x.memory_info().rss for x in procs)
  mx=max(mx,rss)
  n=max(n,len(procs))
  if rss>=62*1024**3:
   for x in procs[::-1]:x.terminate()
   raise MemoryError(rss)
 except (psutil.NoSuchProcess,psutil.ZombieProcess):pass
 time.sleep(.45)
rec=dict(job=name,rc=p.returncode,t0=t0,t1=time.time(),duration=time.time()-t0,max_rss_bytes=mx,nprocesses_max=n,argv=sys.argv[2:])
P('logs/'+name+'_run.json').write_text(json.dumps(rec)+'\n')
print(rec)
sys.exit(p.returncode)
