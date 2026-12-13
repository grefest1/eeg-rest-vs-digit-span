"""Minimal, bounded HTTP Range reader for public OpenNeuro HDF5 files."""
from collections import OrderedDict
from io import SEEK_SET, SEEK_CUR, SEEK_END
from urllib.request import Request, urlopen
class RangeFile:
    def __init__(self, url, block=4*1024*1024, cache_blocks=6):
        self.url, self.block, self.capacity = url, block, cache_blocks
        self.cache, self.pos, self.bytes_read = OrderedDict(), 0, 0
        with urlopen(Request(url, headers={"Range":"bytes=0-0"}), timeout=30) as r:
            if r.status != 206: raise OSError("Server did not honour Range; aborting rather than downloading the full recording.")
            self.size=int(r.headers["Content-Range"].rsplit("/",1)[1])
    def tell(self): return self.pos
    def seek(self, where, whence=SEEK_SET):
        base={SEEK_SET:0,SEEK_CUR:self.pos,SEEK_END:self.size}[whence]
        v=base+where
        if v<0: raise ValueError("negative seek")
        self.pos=v
        return v
    def read(self, n=-1):
        if n<0: n=self.size-self.pos
        n=min(n,max(0,self.size-self.pos))
        if n>64*1024**2: raise OSError("Unexpected large HDF5 read; aborting.")
        out=bytearray()
        while n:
            index, offset=divmod(self.pos,self.block)
            if index not in self.cache:
                lo=index*self.block; hi=min(self.size-1,lo+self.block-1)
                with urlopen(Request(self.url, headers={"Range":f"bytes={lo}-{hi}"}), timeout=30) as r:
                    cr=r.headers.get("Content-Range","")
                    if r.status!=206 or cr!=f"bytes {lo}-{hi}/{self.size}": raise OSError(f"Unexpected Range response: {r.status}, {cr}")
                    b=r.read(hi-lo+2)
                if len(b)!=hi-lo+1: raise OSError("Incomplete range")
                self.bytes_read+=len(b)
                self.cache[index]=b
                if len(self.cache)>self.capacity: self.cache.popitem(last=False)
            b=self.cache[index]; self.cache.move_to_end(index)
            k=min(n,len(b)-offset)
            out.extend(b[offset:offset+k]);self.pos+=k;n-=k
        return bytes(out)
    def readinto(self,b):
        d=self.read(len(b)); b[:len(d)]=d
        return len(d)
    def writable(self): return False
    def readable(self): return True
    def seekable(self): return True
