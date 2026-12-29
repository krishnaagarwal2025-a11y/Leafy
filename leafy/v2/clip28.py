"""Memory-mapped CPU implementation of the pinned CLIP ViT-B/32 vision tower."""
import hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from leafy.v2.features23 import photo
from leafy.v2.source24 import CACHE


def encoder():
    path = Path("artifacts/clip/pytorch_model.bin")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream,"sha256").hexdigest() != "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f":
            raise ValueError("Unexpected CLIP checkpoint")
    state = torch.load(path,weights_only=True,
                       map_location="cpu",mmap=True)
    w = {k.removeprefix("vision_model."):v for k,v in state.items()}
    def norm(x,name):
        return F.layer_norm(x,(768,),w[name+".weight"],w[name+".bias"])
    def linear(x,name):
        return F.linear(x,w[name+".weight"],w[name+".bias"])
    @torch.inference_mode()
    def encode(rgb):
        width,height = rgb.size
        short = min(rgb.size)
        size = (width*224//short,height*224//short)
        x,y = [(n-224)//2 for n in size]
        crop = rgb.resize(size,Image.Resampling.BICUBIC).crop((x,y,x+224,y+224))
        image = torch.from_numpy(np.array(crop)).float()/255
        image = (image-torch.tensor([.48145466,.4578275,.40821073]))/torch.tensor([.26862954,.26130258,.27577711])
        tokens = F.conv2d(image.permute(2,0,1)[None],w["embeddings.patch_embedding.weight"],stride=32)
        seq = torch.cat([w["embeddings.class_embedding"].reshape(1,1,-1),tokens.flatten(2).transpose(1,2)],1)
        seq = norm(seq+w["embeddings.position_embedding.weight"],"pre_layrnorm")
        for i in range(12):
            prefix = f"encoder.layers.{i}."
            h = norm(seq,prefix+"layer_norm1")
            q,k,v = [linear(h,prefix+"self_attn."+a+"_proj").reshape(1,50,12,64).transpose(1,2)
                     for a in "qkv"]
            attn = F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(1,50,768)
            seq = seq+linear(attn,prefix+"self_attn.out_proj")
            h = linear(norm(seq,prefix+"layer_norm2"),prefix+"mlp.fc1")
            seq = seq+linear(h*torch.sigmoid(1.702*h),prefix+"mlp.fc2")
        return F.normalize(F.linear(norm(seq[:,0],"post_layernorm"),w["visual_projection.weight"]),dim=1).numpy()
    return encode


def main():
    from leafy.v2.features28 import additions
    torch.set_num_threads(2)
    encode = encoder()
    rows = additions()
    checked = set()
    from leafy.v2.features26 import validation
    for r in validation()+rows:
        path = CACHE/(r["key"]+".npy")
        if r["label"] in ("healthy","rust","scab") and r["label"] not in checked and path.exists():
            np.testing.assert_allclose(encode(photo(r))[0],np.load(path),atol=1e-5)
            checked.add(r["label"])
    if len(checked)!=3:
        raise ValueError("Missing reference embeddings")
    for r in rows:
        path = CACHE/(r["key"]+".npy")
        if not path.exists():
            np.save(path,encode(photo(r))[0])


if __name__=="__main__":
    main()
