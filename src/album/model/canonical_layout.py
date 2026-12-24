import io
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .canonical64_protocol import COORDINATES, cameras

QUERY_PROTOCOL = 'canonical_rgb_xyz_direction_vit3_v1'


class ALBUMCanonicalGeometryViT(nn.Module):
    def __init__(self, width=768, heads=12, resolution=256, patch=32, layers=3):
        super().__init__()
        if layers!=3 or resolution%patch:raise ValueError('Canonical layout requires a three-layer ViT')
        self.resolution,self.patch=resolution,patch
        self.patchify=nn.Conv2d(9,width,patch,patch)
        self.position=nn.Parameter(torch.zeros(1,3*(resolution//patch)**2,width))
        self.layers=nn.ModuleList([nn.TransformerEncoderLayer(width,heads,width*4,dropout=0.,
            activation='gelu',batch_first=True,norm_first=True) for _ in range(layers)])
        self.norm=nn.LayerNorm(width)

    def forward(self, images, valid):
        n,views,channels,h,w=images.shape
        if (views,channels,h,w)!=(3,9,self.resolution,self.resolution):raise ValueError('Bad canonical input shape')
        images=images.masked_fill(~valid[:,:,None],0)
        tokens=self.patchify(images.reshape(n*3,9,h,w)).flatten(2).transpose(1,2).reshape(n,-1,self.position.shape[-1])
        occupied=F.max_pool2d(valid.reshape(n*3,1,h,w).float(),self.patch,self.patch).flatten(1).reshape(n,-1)>0
        if not occupied.any(1).all():raise ValueError('Selected asset has no visible geometry')
        tokens=tokens+self.position.to(tokens)
        for layer in self.layers:tokens=layer(tokens,src_key_padding_mask=~occupied)
        return self.norm(tokens).masked_fill(~occupied[...,None],0),occupied


class CanonicalReferenceBatch:
    def __init__(self,candidate_ids,bank_ids,indices,xyz,rgb,valid,white):
        self.candidate_ids,self.bank_ids,self.indices=candidate_ids,bank_ids,indices
        self.xyz,self.rgb,self.valid,self.white=xyz,rgb,valid,white

    def select(self, asset_ids, bank_ids, device, dtype):
        ids=asset_ids.detach().cpu().long()
        if bank_ids is not None and not torch.equal(bank_ids.detach().cpu().long(),self.bank_ids):
            raise ValueError('Prefetched layout library routing changed')
        matched=ids[:,:,None]==self.candidate_ids[:,None,:]
        if not (matched.sum(-1)==1).all():raise ValueError('Predicted asset missing or duplicated in layout candidates')
        index=self.indices.gather(1,matched.long().argmax(-1)).flatten()
        if (index<0).any():raise ValueError('Selected asset was not included in the layout prefetch subset')
        xyz=self.xyz[index].to(device=device,dtype=dtype).permute(0,1,4,2,3)
        rgb=self.rgb[index].to(device=device,dtype=dtype).permute(0,1,4,2,3)/255.
        valid=self.valid[index].to(device=device)
        directions=torch.as_tensor(cameras()[:,:3,2].copy(),device=device,dtype=dtype)
        raymap=directions[None,:,:,None,None].expand(len(index),3,3,*valid.shape[-2:])
        return torch.cat((rgb,xyz,raymap),2),valid


def convert_scalar_layout(layout, old_from_q):
    from .pose_refiner import rotation_from_6d, rotation_to_6d
    matrix=old_from_q.to(device=layout.device,dtype=torch.float64)
    linear=matrix[...,:3,:3];length=torch.linalg.vector_norm(linear,dim=-2)
    if not torch.allclose(length,length[...,:1].expand_as(length),rtol=2e-6,atol=2e-8):
        raise ValueError('Canonical label conversion contains nonuniform scaling')
    basis=linear/length[...,None,:]
    eye=torch.eye(3,device=layout.device,dtype=torch.float64)
    if not torch.allclose(basis.transpose(-1,-2)@basis,eye.expand_as(basis),atol=2e-6,rtol=0) or (torch.det(basis)<=0).any():
        raise ValueError('Canonical conversion contains shear/reflection')
    old=layout.double();rotation=rotation_from_6d(old[...,4:])
    center=old[...,:3]+old[...,3:4]*(rotation@matrix[...,:3,3,None]).squeeze(-1)
    scale=old[...,3:4]*length[...,:1]
    return torch.cat((center,scale,rotation_to_6d(rotation@basis)),-1).to(layout.dtype)


class CanonicalLayoutCache:
    def __init__(self, root, *, require_ready=True):
        self.root=Path(root).resolve();self.banks={};self.files={}
        ready=self.root/'STAGED.json'
        if require_ready and not ready.exists():raise ValueError(f'No verified local layout cache: {ready}')
        staged=json.loads(ready.read_text()) if ready.exists() else None
        if staged is not None and staged.get('status')!='passed':raise ValueError('Local staging did not pass')
        def verified_metadata(path):
            raw=path.read_bytes()
            if staged is not None and hashlib.sha256(raw).hexdigest()!=staged['files'].get(str(path.relative_to(self.root))):
                raise ValueError(f'Local canonical metadata changed: {path}')
            return raw
        manifest=json.loads(verified_metadata(self.root/'layout_manifest.json'))
        if not manifest['complete'] or manifest['coordinate_protocol']!=COORDINATES:raise ValueError('Old/incomplete layout coordinate protocol')
        for item in manifest['banks']:
            directory=self.root/item['label'];meta=json.loads(verified_metadata(directory/'layout.meta.json'))
            if meta['storage']!='npzpack_v1' or meta['camera_policy']['resolution']!=256 or not meta['complete']:
                raise ValueError('Unsupported/incomplete canonical raster storage')
            if meta['bank']!=item['bank'] or meta['count']!=item['count'] or meta['coordinate_protocol']!=COORDINATES:
                raise ValueError('Canonical bank identity changed')
            for name in ('offsets.npy','old_from_q.npy'):verified_metadata(directory/name)
            offsets=np.load(directory/'offsets.npy',mmap_mode='r')
            transforms=np.load(directory/'old_from_q.npy')
            if offsets.shape!=(meta['count'],2) or offsets.dtype!=np.uint64 or transforms.shape!=(meta['count'],4,4):
                raise ValueError('Invalid canonical indices/transforms')
            if int(offsets[-1].sum())!=(directory/'rows.npzpack').stat().st_size:
                raise ValueError('Truncated canonical raster pack')
            self.banks[int(item['bank'])]=dict(meta=meta,directory=directory,
                offsets=offsets,transforms=torch.from_numpy(transforms.copy()))

    def validate_reference_bank(self, source, bound_bank=0):
        banks=getattr(source,'banks',{str(bound_bank):source})
        for key,bank in banks.items():
            meta=self.banks[int(key)]['meta']
            for field in ('count','names','asset_uids'):
                if meta[field]!=bank.meta.get(field):raise ValueError(f'Classifier/layout identity mismatch: {key}/{field}')

    def _read(self, bank, code, white):
        entry=self.banks[bank]
        if not 0<=code<entry['meta']['count']:raise ValueError('Canonical code outside bank')
        if bank not in self.files:self.files[bank]=(entry['directory']/'rows.npzpack').open('rb')
        stream=self.files[bank];offset,length=map(int,entry['offsets'][code]);stream.seek(offset)
        raw=stream.read(length)
        if len(raw)!=length:raise IOError('Truncated local canonical cache')
        with np.load(io.BytesIO(raw)) as data:
            return data['xyz'],data['white' if white else 'rgb'],data['valid']

    def prepare(self, batch, white, *, selected_ids=None):
        ids=batch['candidate_ids'].detach().cpu().long();banks=batch['bank_ids'].detach().cpu().long()
        if white.shape!=ids.shape or white.dtype!=torch.bool:raise ValueError('Layout/classification appearance draw mismatch')
        if ids.ndim!=2 or banks.shape!=(len(ids),):raise ValueError('Invalid layout candidate/library shapes')
        required=torch.ones_like(ids,dtype=torch.bool)
        if selected_ids is not None:
            selected=selected_ids.detach().cpu().long()
            if selected.ndim!=2 or len(selected)!=len(ids):raise ValueError('Invalid GT layout prefetch shape')
            matches=selected[:,:,None]==ids[:,None,:]
            if not (matches.sum(-1)==1).all():raise ValueError('GT layout asset missing or duplicated in classification candidates')
            required=matches.any(1)
        unique={};indices=torch.full_like(ids,-1);xyz=[];rgb=[];valid=[]
        for b in range(len(ids)):
            for c in range(ids.shape[1]):
                if not required[b,c]:continue
                key=(int(banks[b]),int(ids[b,c]),bool(white[b,c]))
                if key not in unique:
                    unique[key]=len(xyz);x,color,mask=self._read(*key);xyz.append(x);rgb.append(color);valid.append(mask)
                indices[b,c]=unique[key]
        batch['layout_references']=CanonicalReferenceBatch(ids,banks,indices,
            torch.from_numpy(np.stack(xyz)),torch.from_numpy(np.stack(rgb)),torch.from_numpy(np.stack(valid)),white.clone())
        if 'layout' in batch:
            if batch.get('_layout_coordinates')==COORDINATES:return
            codes_cpu=batch['gt_id'].detach().cpu().long()
            if any((codes<0).any() or (codes>=self.banks[int(bank)]['meta']['count']).any() for bank,codes in zip(banks,codes_cpu)):
                raise ValueError('Canonical GT code outside bank')
            matrices=torch.stack([self.banks[int(bank)]['transforms'][codes] for bank,codes in zip(banks,codes_cpu)])
            batch['layout']=convert_scalar_layout(batch['layout'],matrices)
            batch['_layout_coordinates']=COORDINATES

    def close(self):
        for stream in self.files.values():stream.close()
        self.files={}


def prepare_runtime_references(model, batch, cache=None):
    head=model.instance_latent_decoder
    if getattr(head,'layout_query_protocol','legacy_match_v1')!=QUERY_PROTOCOL:return
    ids=batch['candidate_ids'];device=ids.device
    if 'bank_ids' not in batch:
        batch['bank_ids']=torch.full((len(ids),),getattr(head,'_canonical_bound_bank_id',0),device=device,dtype=torch.long)
    own_cache=cache is None
    if own_cache:cache=CanonicalLayoutCache(head.canonical_layout_cache)
    try:
        cache.validate_reference_bank(head.reference_bank,getattr(head,'_canonical_bound_bank_id',0))
        if 'layout_references' not in batch:cache.prepare(batch,torch.zeros_like(ids,device='cpu',dtype=torch.bool))
        source=head.reference_bank
        routing={'bank_ids':batch['bank_ids'].cpu()} if hasattr(source,'banks') else {}
        if not any(key in batch for key in ('reference_images','reference_features','reference_patch_features')):
            if model.reference_encoder is not None:
                images,indices=source.lookup_packed_cpu(ids.cpu(),training=False,**routing)
                batch['reference_images']=images.to(device)
                batch['reference_image_indices']=indices.to(device)
            else:batch['reference_features']=source.lookup_cpu(ids.cpu(),training=False,**routing).to(device)
        if getattr(head.reference_candidates,'view_encoding',None)=='direction' and 'reference_directions' not in batch:
            batch['reference_directions']=source.lookup_directions(ids.cpu(),device='cpu',dtype=torch.float32,**routing).to(device)
    finally:
        if own_cache:cache.close()
