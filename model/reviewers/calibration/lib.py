import ctypes as ct, sys, numpy as np, os
sys.dont_write_bytecode=True
H=os.path.dirname(os.path.abspath(__file__))
L=ct.CDLL(os.path.join(H,"core.so"))
P=np.ctypeslib.ndpointer
S,SP,AO,CM,VM,TP,SOLO=range(7)
def landscape(n,k,rng):
    tables=rng.random((n,2**(k+1)))
    pos=np.zeros((n,k+1),dtype=np.int32)
    for i in range(n):
        others=np.delete(np.arange(n),i)
        pos[i]=np.concatenate(([i],rng.choice(others,size=k,replace=False)))
    F=np.empty(2**n,dtype=np.float64)
    L.gen_F(ct.c_int(n),ct.c_int(k),tables.ctypes.data_as(ct.c_void_p),pos.ctypes.data_as(ct.c_void_p),F.ctypes.data_as(ct.c_void_p))
    return F
def run(F,n,cond,m,s,T,nostop,cap,capT,seed,np_,th,cps,dose=None,nds=None,dmax=30000):
    th=np.asarray(th,dtype=np.float64);cps=np.asarray(cps,dtype=np.int32);nth=len(th);ncp=len(cps)
    he=np.empty((np_,nth),dtype=np.int32);ht=np.empty((np_,nth),dtype=np.int32);ba=np.empty((np_,ncp));dg=np.empty((np_,9))
    vp=ct.c_void_p
    L.run_batch(F.ctypes.data_as(vp),ct.c_int(n),ct.c_int(cond),ct.c_int(m),ct.c_int(s),ct.c_int(T),ct.c_int(nostop),ct.c_long(cap),ct.c_long(capT),ct.c_uint64(seed),ct.c_int(np_),ct.c_int(nth),th.ctypes.data_as(vp),he.ctypes.data_as(vp),ht.ctypes.data_as(vp),ct.c_int(ncp),cps.ctypes.data_as(vp),ba.ctypes.data_as(vp),dg.ctypes.data_as(vp),
      dose.ctypes.data_as(vp) if dose is not None else None,nds.ctypes.data_as(vp) if nds is not None else None,ct.c_int(dmax))
    return he,ht,ba,dg
CELLS=[(22,4,3,50,4000),(22,6,3,50,4000),(22,8,3,50,4000),(22,10,3,50,4000),(22,12,3,50,4000),(14,6,2,32,1000),(18,8,2,41,2000),(26,12,4,59,8000)]
GRID=np.round(np.arange(0.40,1.0001,0.005),3)
