"""Exercise the relative package import and single-owner facade in a disposable, local directory."""
from support import *
from ultra_rtbm import native
import shutil,tempfile,importlib.util

def same(a,b):
    if isinstance(a,np.ndarray):
        assert a.dtype==b.dtype and a.shape==b.shape and not a.dtype.hasobject
        assert a.tobytes()==b.tobytes()
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k,v in a.items():same(v,b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):same(x,y)
    else:assert a==b

def main(tag):
    verify()
    name='ultra_rtbm.gpu_classify_adapter'
    assert name not in sys.modules and not os.environ.get('ULTRA_RTBM_CLASSIFY_LIB_DIR')
    tests={}
    with tempfile.TemporaryDirectory(dir=HERE/'tmp')as temp:
        root=Path(temp)
        module=root/'gpu_classify_adapter.py'
        shutil.copyfile(HERE/module.name,module)
        spec=importlib.util.spec_from_file_location(name,module)
        g=importlib.util.module_from_spec(spec)
        sys.modules[name]=g
        spec.loader.exec_module(g)
        assert g._native() is native
        tests['relative_import']=True
        no_gpu()
        assert not g.probe_gpu_classify_available()[0]
        tests['missing_rejected']=True
        no_gpu()
        lib=root/'lib'
        lib.mkdir()
        for k in ('lib4.sha256','libclassify4.so','libfinish4.so'):
            shutil.copyfile(HERE/k,lib/k)
        with (lib/'libclassify4.so').open('ab')as f:f.write(b'bad')
        ok,reason=g.probe_gpu_classify_available()
        assert not ok and 'SHA mismatch' in reason
        tests['changed_library_rejected']=True
        no_gpu()
        shutil.copyfile(HERE/'libclassify4.so',lib/'libclassify4.so')
        os.environ['ULTRA_RTBM_CLASSIFY_LIB_DIR']=str(HERE)
        assert g._path('libfinish4.so',None)==HERE/'libfinish4.so'
        assert g._path('libfinish4.so',lib)==lib/'libfinish4.so'
        del os.environ['ULTRA_RTBM_CLASSIFY_LIB_DIR']
        assert g._path('libfinish4.so',None)==lib/'libfinish4.so'
        tests['lookup']=True
        with make(root,1)as api:
            s=api._prepare('cpu-exact')
            no_gpu()
            orig=s.setup['payload_digest']
            s.setup['payload_digest']='0'*64
            try:
                try:g.GPUClassifyEngine(s)
                except ValueError as exc:assert 'cache identity' in str(exc)
                else:raise AssertionError('wrong cache permitted')
            finally:s.setup['payload_digest']=orig
            no_gpu()
            tests['wrong_identity_rejected']=True
            ok,msg=g.probe_gpu_classify_available()
            assert ok,msg
            tests['probe']=msg
            with g.GPUClassifyEngine(s)as engine:
                checks=[]
                for i,form in [(0,'index'),(22,'key'),(58,'record')]:
                    item=s.e.Q[i]
                    _,z=native.classify(s.e,item)
                    arg=dict(index=i,key=item['key'],record=item)[form]
                    _,x=engine.classify_query(arg)
                    same(z,x)
                    checks.append(dict(index=i,form=form,fields=len(z),map_elements=x['pair_map'].size))
                tests['reference_matches']=checks
                tests['threads']=g._threads()
            engine.close()
            assert engine.closed
        sys.modules.pop(name)
    assert not root.exists()
    tests['cleanup']=True
    save(tag+'.json',tests)
    print(tests,flush=True)
if __name__=='__main__':main(sys.argv[1])
