import struct,zlib,math
from pathlib import Path
CONTRACT={'coordinate_space':'world_blender_z_up','gamma_correction':False,'color_transform':'none','channels':['X','Y','Z'],'pixel_type':'HALF','pass':'Cycles Normal','invalid':[0,0,0]}
def header(path):
 data=Path(path).read_bytes()
 if data[:8]!=b'\x76\x2f\x31\x01\x02\x00\x00\x00':raise ValueError('Expected scanline EXR v2')
 pos=8;attrs={}
 while data[pos]:
  end=data.index(0,pos);name=data[pos:end].decode();pos=end+1
  end=data.index(0,pos);kind=data[pos:end];pos=end+1
  size=struct.unpack_from('<I',data,pos)[0];pos+=4;attrs[name]=(kind,data[pos:pos+size]);pos+=size
 pos+=1;c=attrs['channels'][1];i=0;channels=[]
 while c[i]:
  end=c.index(0,i);name=c[i:end].decode();typ=struct.unpack_from('<i',c,end+1)[0]
  if typ not in (1,2) or struct.unpack_from('<2i',c,end+9)!=(1,1):raise ValueError('Invalid normal channel')
  channels.append((name,typ));i=end+17
 if len(channels)!=3 or len({t for n,t in channels})!=1:raise ValueError('Expected 3 matching normal channels')
 if attrs['compression'][1]!=b'\x03':raise ValueError('Expected ZIP compression')
 return data,pos,attrs,channels

def blocks(data,pos,attrs,channels,fast=False):
 x0,y0,x1,y1=struct.unpack('<4i',attrs['dataWindow'][1]);w=x1-x0+1;h=y1-y0+1;bpp=2 if channels[0][1]==1 else 4
 for i in range((h+15)//16):
  offset=struct.unpack_from('<Q',data,pos+8*i)[0];y,size=struct.unpack_from('<iI',data,offset);rows=min(16,h-(y-y0));expected=rows*w*3*bpp
  raw=data[offset+8:offset+8+size]
  if size<expected:
   pred=zlib.decompress(raw)
   if len(pred)!=expected:raise ValueError('Corrupt ZIP normal length')
   if fast:
    import numpy as np
    values=np.frombuffer(pred,dtype=np.uint8);delta=values.astype(np.int64)-128;delta[0]=values[0];shuffled=np.cumsum(delta).astype(np.uint8);out=np.empty(expected,dtype=np.uint8);mid=(expected+1)//2;out[::2]=shuffled[:mid];out[1::2]=shuffled[mid:];raw=out.tobytes()
   else:
    shuffled=bytearray(pred);prev=shuffled[0]
    for j in range(1,len(shuffled)):prev=(prev+shuffled[j]-128)&255;shuffled[j]=prev
    raw=bytearray(expected);mid=(expected+1)//2;raw[::2]=shuffled[:mid];raw[1::2]=shuffled[mid:]
  if len(raw)!=expected:raise ValueError('Truncated normal EXR')
  yield y-y0,rows,w,raw

def ensure_half(path):
 import numpy as np
 data,pos,attrs,channels=header(path);x0,y0,x1,y1=struct.unpack('<4i',attrs['dataWindow'][1]);w=x1-x0+1;h=y1-y0+1
 names=[n for n,t in channels]
 order=[names.index(k) for k in ('X','Y','Z')] if set(names)=={'X','Y','Z'} else [names.index(k) for k in ('R','G','B')]
 image=np.empty((h,3,w),dtype=np.float32)
 for y,rows,width,raw in blocks(data,pos,attrs,channels,fast=True):image[y:y+rows]=np.frombuffer(raw,dtype='<f2' if channels[0][1]==1 else '<f4').reshape(rows,3,w)[:,order,:]
 lengths=np.sqrt((image*image).sum(axis=1))
 if not np.isfinite(image).all() or np.max(lengths)>1.02:raise ValueError('Normal contains nonfinite/non-unit-range values')
 stats={'nonzero_pixels':int((lengths>1e-6).sum()),'maximum_length':float(lengths.max()),'minimum_component':float(image.min()),'maximum_component':float(image.max())}
 attrs=dict(attrs);attrs['channels']=(b'chlist',b''.join(n.encode()+b'\x00'+struct.pack('<iB3xii',1,0,1,1) for n in ['X','Y','Z'])+b'\x00')
 for n in ['chromaticities','adoptedNeutral','whiteLuminance','ocio:colorspace']:attrs.pop(n,None)
 attrs['normalSpace']=(b'string',b'world_blender_z_up');attrs['normalEncoding']=(b'string',b'raw_signed_no_gamma')
 head=bytearray(b'\x76\x2f\x31\x01\x02\x00\x00\x00')
 for n,(kind,payload) in attrs.items():head.extend(n.encode()+b'\x00'+kind+b'\x00'+struct.pack('<I',len(payload))+payload)
 head.append(0);encoded=[]
 for y in range(0,h,16):
  raw=image[y:y+16].astype('<f2').tobytes();a=np.frombuffer(raw,dtype=np.uint8);sh=np.concatenate((a[::2],a[1::2]));pr=sh.copy();pr[1:]=(sh[1:].astype(np.int16)-sh[:-1]+128).astype(np.uint8);comp=zlib.compress(pr.tobytes(),4);payload=comp if len(comp)<len(raw) else raw;encoded.append(struct.pack('<iI',y+y0,len(payload))+payload)
 off=len(head)+8*len(encoded);table=bytearray()
 for b in encoded:table.extend(struct.pack('<Q',off));off+=len(b)
 tmp=Path(path).with_suffix('.normal.tmp');tmp.write_bytes(head+table+b''.join(encoded));tmp.replace(path)
 return stats

def validate_values(path):
 data,pos,attrs,channels=header(path)
 if channels!=[('X',1),('Y',1),('Z',1)]:raise ValueError('Expected HALF X/Y/Z')
 if attrs.get('normalEncoding')!=(b'string',b'raw_signed_no_gamma'):raise ValueError('Missing raw normal encoding')
 nonzero=0
 for y,rows,w,raw in blocks(data,pos,attrs,channels):
  for row in range(rows):
   off=row*3*w*2
   xyz=[struct.unpack_from('<'+str(w)+'e',raw,off+k*w*2) for k in range(3)]
   for x,y,z in zip(*xyz):
    norm=x*x+y*y+z*z
    if not math.isfinite(norm) or norm>1.041:raise ValueError('Invalid normal vector')
    nonzero+=norm>1e-12
 if not nonzero:raise ValueError('All normal vectors are zero')
 return {'nonzero_pixels':nonzero}
