import numpy as np
import torch


def sample_prepared_views(pool, layout, rng=np.random):
    images,masks=pool['images'],pool['masks']
    if len(images)<4 or len(set(pool['frames']))!=len(images):raise ValueError('Need four distinct real observations')
    indices=np.asarray(rng.choice(len(images),4,replace=False),dtype=np.int64)
    chosen=torch.from_numpy(indices)
    selected=masks[chosen].bool()
    pixels=torch.nonzero(selected[0],as_tuple=False)
    if not len(pixels):raise ValueError('Random anchor has an empty instance mask')
    pixel=pixels[int(rng.randint(len(pixels)))] if hasattr(rng,'randint') else pixels[int(rng.integers(len(pixels)))]
    click=torch.tensor([[float(pixel[1])+.5,float(pixel[0])+.5]],dtype=torch.float32)
    transform=pool['old_to_view'][int(indices[0])].to(layout)
    changed=layout.clone()
    changed[:,:3]=layout[:,:3]@transform[:3,:3].T+transform[:3,3]
    changed[:,4:7]=layout[:,4:7]@transform[:3,:3].T
    changed[:,7:10]=layout[:,7:10]@transform[:3,:3].T
    return dict(images=images[chosen].float()/255.,instance_masks=selected[None],prompt_points=click,
                layout=changed,ids=torch.tensor([pool['frames'][int(i)] for i in indices]))


def query_identity(query):
    import hashlib,json
    value={k:query[k] for k in ('bank','scene','model_indices','gt_id','candidate_ids','frames','file')}
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
