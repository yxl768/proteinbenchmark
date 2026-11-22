"""Official Meta IF1 checkpoint solely for native tokenizer architecture arguments."""
from .io import ROOT,fetch,sha256,dump,stamp

def main():
    url='https://dl.fbaipublicfiles.com/fair-esm/models/esm_if1_gvp4_t16_142M_UR50.pt'
    root=ROOT/'resources/esm_if1'; p=fetch(url,root/'esm_if1_gvp4_t16_142M_UR50.pt')
    dump(root/'staging.json',{'created_at_utc':stamp(),'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,
        'sha256':sha256(p),'source':url,'upstream_checksum_status':'No independent published digest obtained; SHA records actual HTTPS author download and locks local copy',
        'purpose':'Use native author architecture args; DPLM tokenizer encoder weights come from its own frozen checkpoint, no silent replacement with IF1 weights',
        'GPU_hours':0})
    print(p.name,p.stat().st_size,flush=True)

if __name__=='__main__': main()
