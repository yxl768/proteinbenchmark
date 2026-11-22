"""Interpret data opcodes as inert records; never import or invoke a pickle-supplied callable."""
from dataclasses import dataclass
from pathlib import Path
import json,pickletools,mmap,zipfile,zlib
from conformation_grounding.io import ROOT,dump,load,sha256

RES=ROOT/'resources/cryptobank_extension_20261117'
@dataclass(slots=True)
class Buffer:
    offset:int
    size:int
@dataclass(slots=True)
class Node:
    kind:object
    args:object
    state:object=None

def tree(path):
    stack=[];memo=[];marker=object();globals_seen=set();total=path.stat().st_size
    with path.open('rb') as f:
        def popmark():
            i=len(stack)-1
            while stack[i] is not marker:i-=1
            result=stack[i+1:];del stack[i:];return result
        while True:
            b=f.read(1);assert b
            op=pickletools.code2op[b.decode('latin1')];n=op.name
            if n in ('PROTO','FRAME'):op.arg.reader(f)
            elif n=='MEMOIZE':memo.append(stack[-1])
            elif n in ('BINGET','LONG_BINGET'):stack.append(memo[op.arg.reader(f)])
            elif n=='MARK':stack.append(marker)
            elif n=='EMPTY_TUPLE':stack.append(())
            elif n=='EMPTY_LIST':stack.append([])
            elif n=='EMPTY_DICT':stack.append({})
            elif n=='NONE':stack.append(None)
            elif n in ('NEWTRUE','NEWFALSE'):stack.append(n=='NEWTRUE')
            elif n in ('TUPLE1','TUPLE2','TUPLE3'):
                k=int(n[-1]);xs=tuple(stack[-k:]);del stack[-k:];stack.append(xs)
            elif n=='TUPLE':stack.append(tuple(popmark()))
            elif n=='APPENDS':
                xs=popmark();stack[-1].extend(xs)
            elif n=='APPEND':
                x=stack.pop();stack[-1].append(x)
            elif n=='SETITEMS':
                xs=popmark();stack[-1].update(zip(xs[::2],xs[1::2],strict=True))
            elif n=='SETITEM':
                val=stack.pop();key=stack.pop();stack[-1][key]=val
            elif n=='STACK_GLOBAL':
                name=stack.pop();module=stack.pop();assert isinstance(name,str) and isinstance(module,str)
                k=module+'.'+name;globals_seen.add(k);stack.append(k)
            elif n in ('REDUCE','NEWOBJ'):
                args=stack.pop();kind=stack.pop();assert isinstance(kind,str);stack.append(Node(kind,args))
            elif n=='BUILD':
                st=stack.pop();assert isinstance(stack[-1],Node);stack[-1].state=st
            elif n in ('BINUNICODE','BINBYTES','BYTEARRAY8','BINBYTES8','BINUNICODE8','SHORT_BINBYTES','SHORT_BINUNICODE'):
                w=1 if n.startswith('SHORT_') else 8 if n.endswith('8') else 4
                length=int.from_bytes(f.read(w),'little');assert length<=total-f.tell()
                if 'UNICODE' in n and length<=144:stack.append(f.read(length).decode('utf8'))
                else:stack.append(Buffer(f.tell(),length));f.seek(length,1)
            elif n in ('BININT','BININT1','BININT2','LONG1','LONG4','BINFLOAT'):stack.append(op.arg.reader(f))
            elif n=='STOP':
                assert len(stack)==1 and not f.read(1);return stack.pop(),sorted(globals_seen)
            else:raise ValueError('Unsupported data opcode: '+n)

def brief(x,level=0):
    if level>9:return '...'
    if isinstance(x,Node):return [x.kind,brief(x.args,level+1),brief(x.state,level+1)]
    if isinstance(x,Buffer):return ['buffer',x.offset,x.size]
    if isinstance(x,(list,tuple)):return {'length':len(x),'items':[brief(v,level+1) for v in x[:(3 if len(x)>12 else 10)]]}
    if isinstance(x,dict):return {str(k):brief(v,level+1) for k,v in list(x.items())[:5]}
    return str(x)[:100] if isinstance(x,str) else x

def run():
    p=RES/'dataset.opcodes'
    import shutil
    zpath=RES/'cryptobank_dataset_11_08_2025.zip'
    receipt=load(RES/'data_receipt.json');assert sha256(zpath)==receipt['sha256']
    with zipfile.ZipFile(zpath) as z:
        info,=z.infolist();assert info.filename=='cryptobank_dataset_11_08_2025.pkl'
        if not p.exists():
            tmp=p.with_suffix('.tmp')
            with z.open(info) as src,tmp.open('wb') as out:shutil.copyfileobj(src,out,4<<20)
            tmp.replace(p)
        assert p.stat().st_size==info.file_size
        crc=0
        with p.open('rb') as f:
            for b in iter(lambda:f.read(4<<20),b''):crc=zlib.crc32(b,crc)
        assert crc==info.CRC
    obj,names=tree(p);mgr=obj.state['_mgr'];blocks,axes=mgr.args
    print('SAFE_BLOCKS',len(blocks),'GLOBAL_NAMES',len(names))
    dump(RES/'data_layout.json',dict(blocks=[dict(block=i,placement=brief(b.args[1]),content=brief(b.args[0])) for i,b in enumerate(blocks)],axes=brief(axes),global_names_recorded_never_called=names))
    return p,blocks,axes

if __name__=='__main__':run()
