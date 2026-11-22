"""Convert complete SEQRES plus sparse measured ATOM rows to the official ProteinMPNN input dict."""
from math import isfinite, nan
from pathlib import Path


THREE='ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split()
ONE=dict(zip(THREE,'ARNDCQEGHILKMFPSTWYV'))
ATOMS=('N','CA','C','O')


def parse_seqres_pdb(path_to_pdb,input_chain_list=None,ca_only=False):
    assert input_chain_list is None and not ca_only
    sequences={};starts={};coordinates={}
    for line in Path(path_to_pdb).read_text().splitlines():
        if line.startswith('SEQRES'):
            _,_,chain,size,*aa=line.split()
            seq=sequences.setdefault(chain,[])
            seq.extend(ONE[x] for x in aa)
            assert len(seq)<=int(size)
        elif line.startswith('REMARK 950 SEQRES_START '):
            _,_,_,chain,start=line.split();assert chain not in starts
            starts[chain]=int(start)
        elif line.startswith('ATOM  '):
            atom,chain=line[12:16].strip(),line[21]
            assert atom in ATOMS and line[16]==' ' and line[26]==' ' and float(line[54:60])==1
            index=int(line[22:26])-starts[chain]
            assert 0<=index<len(sequences[chain]) and ONE[line[17:20]]==sequences[chain][index]
            key=chain,index,atom
            xyz=[float(line[a:a+8]) for a in (30,38,46)]
            assert key not in coordinates and all(map(isfinite,xyz));coordinates[key]=xyz
    assert len(starts)==2 and starts.keys()==sequences.keys()
    result={'name':Path(path_to_pdb).stem,'num_of_chains':len(sequences),'seq':''}
    for chain,seq in sorted(sequences.items()):
        full=''.join(seq);result['seq_chain_'+chain]=full;result['seq']+=full
        for i in range(len(full)):
            assert sum((chain,i,atom) in coordinates for atom in ATOMS) in (0,4)
        result['coords_chain_'+chain]={atom+'_chain_'+chain:[coordinates.get((chain,i,atom),[nan,nan,nan]) for i in range(len(full))] for atom in ATOMS}
    return [result]
