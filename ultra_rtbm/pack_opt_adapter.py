"""Configurable exact postprocessing on one engine and one live query at a time.

All eligibility, independent rank() checks, replayed CPU paths and serialization
remain in the pinned reference. No state is shared between concurrent engines.
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import numpy as np
from . import reference

PARTS=("uid","nominate","medoid","features","fill")
DEFAULT_PACK="all"

def parse(options):
    if options is None:options=DEFAULT_PACK
    if options=="off":return ()
    if options=="all":return PARTS
    if not isinstance(options,str):raise ValueError("expected comma-separated pack flags")
    values=options.split(',')
    if not values or len(values)!=len(set(values)) or not set(values)<=set(PARTS):
        raise ValueError("unknown or duplicate pack flags")
    return tuple(p for p in PARTS if p in values)

@lru_cache(maxsize=32)
def _upper(n,k):
    result=np.triu_indices(n,k)
    for a in result:a.flags.writeable=False
    return result

def _ascii(s):
    return np.frombuffer(s.encode('ascii'),dtype='u1')

def _matches(s,t,i,j):
    target=_ascii(t)[j]
    return int(np.count_nonzero((_ascii(s)[i]==target)&(target!=78)))

def _gap(mask,n):
    direct=np.flatnonzero(mask)
    ordered=np.empty(len(direct)+2,dtype=np.intp)
    ordered[0]=-1
    ordered[1:-1]=direct
    ordered[-1]=n
    return np.diff(ordered)-1

def _types(alphabet):
    lut=np.full(256,255,dtype='u1')
    for i,letter in enumerate(alphabet):lut[ord(letter)]=i
    lut.flags.writeable=False
    def encode(seq):
        typ=lut[_ascii(seq)]
        if np.any(typ==255):raise ValueError("unknown template letter")
        return typ
    return encode

class PackAdapter:
    """Scoped replacement of the five independent, exact CPU subroutines."""
    def __init__(self,e):
        self.e=e
        self.active=False
        self._clear()
        # Only extract named functions from the same pin-verified source used for
        # the baseline. This does not execute any upstream module initialization.
        env=dict(np=np,M=e.M)
        reference.definitions(e.assets,env,'M2/engine.py','medoid',replace=[
            ('a,b=np.triu_indices(n,1)','a,b=upper(n,1)'),
            ('  u,s,vt=np.linalg.svd(((p-x)*w).swapaxes(1,2)@(g-y))',
             '  px=p-x;gy=g-y\n  u,s,vt=np.linalg.svd((px*w).swapaxes(1,2)@gy)'),
            ('  delta=(p-x)@(u@vt)-(g-y)','  delta=px@(u@vt)-gy'),
            ('   w=np.zeros((len(i),L));w[:,sl]=overlap[:,sl]',
             '   if sl.start is None and sl.stop is None: weights=np.empty((len(i),L))\n   weights.fill(0.);w=weights;w[:,sl]=overlap[:,sl]'),
            ('    w=overlap/(1+r2/max(d,5.-step)**2)**2',
             '    if step<3:w=overlap/(1+r2/max(d,5.-step)**2)**2')])
        env["upper"]=_upper
        self.medoid=env["medoid"]
        env=dict(np=np,A=e.A,direct=e.direct,safe=e.safe,matches=_matches,gaps=_gap)
        reference.definitions(e.assets,env,'M2/engine.py','features',replace=[
            ("sum(s[a]==t[b]!='N'for a,b in zip(ii,jj))","matches(s,t,ii,jj)"),
            ('np.diff(np.r_[-1,np.flatnonzero(mask),len(s)])-1','gaps(mask,len(s))')])
        self.features=env["features"]
        env=dict(np=np,orthogonal=e.orthogonal,hashlib=e.hashlib,types=_types(e.ALPH),matches=_matches,chars=_ascii)
        reference.definitions(e.assets,env,'M2/compact.py','fill confidence',replace=[
            ("np.array([ALPH.index(b)for b in t['seq']],dtype='u1')","types(t['seq'])"),
            ("sum(s[k]==t['seq'][m[k]]!='N'for k in idx)","matches(s,t['seq'],idx,m[idx])"),
            ("np.array(list(s))!='N'","chars(s)!=78"),
            ('cum=np.r_[0,count.cumsum()]','cum=np.empty(len(count)+1,dtype=count.dtype);cum[0]=0;count.cumsum(out=cum[1:])')])
        self.fill=env["fill"]
    def _clear(self):
        self._q=None
        self._h={}
        self._scores=None
        self._order=None
        self.hits=0
        self.misses=0
    def _pre_u(self,q,uid):
        if self._q is None:self._q=q
        if self._q is not q:
            # A separately prepared pack must not consume another q's matrix.
            return self.raw_pre_u(q,uid)
        h=self._h.get(uid)
        if h is None:
            h=self.raw_pre_u(q,uid)
            self._h[uid]=h
            self.misses+=1
        else:
            self.hits+=1
        return h
    def _nominate(self,z,tier,used):
        scores=z['retrieval']
        if self._scores is not scores:
            self._order=np.argsort(-scores,kind='stable')
            self._scores=scores
        order=self._order
        ix=order[z['tier'][order]==tier]
        z['retrieval_rank'][ix]=np.arange(1,len(ix)+1,dtype=z['retrieval_rank'].dtype)
        decision=z['decision']
        good=z['n_usable'][ix]>=2
        decision[ix[~good]]=2
        ix=ix[good]
        js=z['eligible_rows'][ix]
        chains=self.e.A
        pdbs=set()
        uids=set()
        out=[]
        # Rank includes low-support and duplicate rows. Continue classifying
        # every rejection after filling the capacity.
        for pos,j,u in zip(ix.tolist(),js.tolist(),self.e.units[js].tolist()):
            p=chains[j]['pdb']
            if p in used:reason=7
            elif p in pdbs:reason=3
            elif u in uids:reason=4
            elif len(out)>=20:reason=5
            else:
                reason=6
                out.append((pos,j))
                pdbs.add(p)
                uids.add(u)
            decision[pos]=reason
        return out
    @contextmanager
    def query(self,parts,*,prepared=None):
        """prepared, if supplied by the classifier, is a live (q, UID-to-h) pair.
        Borrow it only inside the lease. The producer retains lifetime ownership.
        """
        if self.active:raise RuntimeError("pack query already active")
        if len(set(parts))!=len(parts) or not set(parts)<=set(PARTS):raise ValueError("unknown or duplicate pack component")
        e=self.e
        old={}
        self.active=True
        try:
            self._clear()
            self.raw_pre_u=e.pre_u
            if prepared is not None and "uid" in parts:
                self._q,h=prepared
                self._h=dict(h)
            options=dict(uid=('pre_u',self._pre_u),nominate=('nominate',self._nominate),
                         medoid=('medoid',self.medoid),features=('features',self.features),fill=('fill',self.fill))
            for option in parts:
                attr,value=options[option]
                old[attr]=getattr(e,attr)
                setattr(e,attr,value)
            yield self
        finally:
            for attr,value in old.items():setattr(e,attr,value)
            self._clear()
            self.raw_pre_u=None
            self.active=False
    def full(self,a,out,reuse_q,parts):
        with self.query(parts):
            stats=reference.full(self.e,a,out,reuse_q)
            stats.update(uid_hits=self.hits,uid_misses=self.misses)
            return stats

