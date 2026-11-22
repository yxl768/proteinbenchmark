"""Stage only the small ESM3 structure encoder, never the multi-GB language model."""
from .io import ROOT,fetch,dump,sha256

def main():
    revision='47f0545b2b6daf26a93439a3cd610f4f7f3d5478'
    name='data/weights/esm3_structure_encoder_v0.pth'
    path=fetch(f'https://huggingface.co/biohub/esm3-sm-open-v1/resolve/{revision}/{name}',
               ROOT/'resources/esm3_encoder'/name,'467acbaee703ba3ccde6e75241a912a316952e5ff071355f85c1d33c68704f40')
    dump(ROOT/'resources/esm3_encoder/staging.json',{'model_id':'biohub/esm3-sm-open-v1','revision':revision,
        'component':'StructureTokenEncoder only, NOT 1.4B full multimodal transformer',
        'path':path.relative_to(ROOT).as_posix(),'sha256':sha256(path),'bytes':path.stat().st_size,
        'inference_status':'NOT_RUN','source':'https://github.com/Biohub/esm/blob/main/esm/pretrained.py'})

if __name__=='__main__': main()
