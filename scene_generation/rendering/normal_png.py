import struct,zlib,math
from pathlib import Path
CONTRACT={'coordinate_space':'world_blender_z_up','gamma_correction':False,'color_transform':'none','channels':['R=X','G=Y','B=Z'],'pixel_type':'uint8','pass':'Cycles Normal','encoding':'round(clip((normal+1)/2,0,1)*255)','decode':'normal=2*RGB/255-1; RGB=(0,0,0) means invalid','invalid':[0,0,0],'maximum_component_quantization_error':1/255}
SIGNATURE=b'\x89PNG\r\n\x1a\n'
def chunk(kind,data):return struct.pack('>I',len(data))+kind+data+struct.pack('>I',zlib.crc32(kind+data)&0xffffffff)
def sanitize_vectors(im):
 import numpy as np
 finite=np.isfinite(im).all(axis=2)
 nonfinite=int((~finite).sum())
 limit=max(1, int(finite.size*0.0001))
 if nonfinite>limit:
  raise ValueError(f'Too many nonfinite normal pixels: {nonfinite}/{finite.size} (limit {limit})')
 coordinates=np.argwhere(~finite).tolist()
 im=im.copy()
 im[~finite]=0
 length=np.sqrt((im*im).sum(axis=2))
 if not np.isfinite(length).all() or length.max()>1.02:
  raise ValueError('Invalid finite raw normal vector length')
 valid=finite & (length>1e-6)
 return im,length,valid,{'nonfinite_pixels':nonfinite,'nonfinite_pixel_coordinates_yx':coordinates,'nonfinite_pixel_limit':limit,'invalid_pixels':int((~valid).sum())}

def from_exr(source,destination):
 import numpy as np
 from normal_exr import header,blocks
 data,pos,attrs,channels=header(source);names=[n for n,t in channels];order=[names.index(k) for k in ('X','Y','Z')] if set(names)=={'X','Y','Z'} else [names.index(k) for k in ('R','G','B')]
 rows=[]
 for y,count,w,raw in blocks(data,pos,attrs,channels,fast=True):rows.append(np.frombuffer(raw,dtype='<f2' if channels[0][1]==1 else '<f4').reshape(count,3,w)[:,order,:].transpose(0,2,1))
 im=np.concatenate(rows).astype(np.float32)
 im,length,valid,diagnostics=sanitize_vectors(im)
 v=np.ascontiguousarray(np.rint(np.clip((im+1)*0.5,0,1)*255).astype(np.uint8));v[~valid]=0
 h,w,_=v.shape;flat=v.reshape(h,-1);sub=flat.copy();sub[:,3:]=(flat[:,3:].astype(np.int16)-flat[:,:-3]).astype(np.uint8)
 payload=b''.join(b'\1'+row.tobytes() for row in sub)
 out=SIGNATURE+chunk(b'IHDR',struct.pack('>IIBBBBB',w,h,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(payload,4))+chunk(b'IEND',b'')
 dst=Path(destination);tmp=dst.with_suffix('.normal.tmp');tmp.write_bytes(out);tmp.replace(dst)
 return {**diagnostics,'nonzero_pixels':int(valid.sum()),'maximum_length':float(length.max()),'minimum_component':float(im.min()),'maximum_component':float(im.max()),'bytes':len(out)}

def validate_values(path):
 data=Path(path).read_bytes();assert data.startswith(SIGNATURE);pos=8;pieces=[];shape=None;seen=[]
 while pos<len(data):
  size=struct.unpack_from('>I',data,pos)[0];kind=data[pos+4:pos+8];payload=data[pos+8:pos+8+size];crc=struct.unpack_from('>I',data,pos+8+size)[0];pos+=size+12
  if zlib.crc32(kind+payload)&0xffffffff!=crc:raise ValueError('Normal PNG CRC mismatch')
  if kind in [b'gAMA',b'sRGB',b'iCCP']:raise ValueError('Normal PNG must not carry gamma/color profile chunks')
  seen.append(kind)
  if kind==b'IHDR':shape=struct.unpack('>IIBBBBB',payload)
  if kind==b'IDAT':pieces.append(payload)
 if shape is None or shape[2:]!=(8,2,0,0,0) or seen[-1]!=b'IEND':raise ValueError('Invalid normal PNG encoding')
 w,h=shape[:2];raw=zlib.decompress(b''.join(pieces));stride=1+w*3
 if len(raw)!=h*stride:raise ValueError('Normal PNG decoded length mismatch')
 count=0
 for y in range(h):
  offset=y*stride
  if raw[offset]!=1:raise ValueError('Expected numeric Sub-filter normal PNG')
  row=bytearray(raw[offset+1:offset+stride])
  for i in range(3,len(row)):row[i]=(row[i]+row[i-3])&255
  for a,b,c in zip(row[::3],row[1::3],row[2::3]):
   if a==b==c==0:continue
   length=sum((2*v/255-1)**2 for v in (a,b,c))
   if not math.isfinite(length) or length>1.06:raise ValueError('Normal PNG vector is out of unit range')
   count+=1
 if not count:raise ValueError('Normal image is all invalid')
 return {'nonzero_pixels':count,'no_gamma_chunks':True}
