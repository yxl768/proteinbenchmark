"""Accept a corroborated zero-length reviewed taxon export in the frozen screen."""
import requests
from unittest.mock import patch
from conformation_grounding.io import load,sha256
from evaluation import strict_lab_metabolism_20261120 as lab
from evaluation.pocket_family_blind_20261115 import freeze


def main():
    original=lab.metabolic_accessions
    taxa=lab.TAXA
    assert sha256(lab.__file__)==load(lab.EXP/'selection_protocol.json')['discovery_code_sha256']
    freeze(lab.EXP/'taxonomy_reader_amendment.json',dict(original_sha256=sha256(lab.__file__),implementation_sha256=sha256(__file__),
        handling='A header-only export contributes zero accessions only after the UniProtKB search endpoint independently reports X-Total-Results=0 for the identical query. Retain the taxon, all other downloads and all eligibility criteria.'))
    def accessions():
        allowed=set();counts={}
        for tax in taxa:
            path=lab.RES/'taxonomy'/f'{tax}.tsv'
            try:
                with patch.object(lab,'TAXA',(tax,)):selected,record=original()
                allowed.update(selected);counts.update(record)
            except AssertionError:
                assert path.read_text(encoding='utf8').splitlines()==['Entry\tOrganism (ID)\tProtein names']
                source=load(path.with_suffix('.source.json'));assert sha256(path)==source['sha256']
                target=path.with_suffix('.zero.json')
                if not target.is_file():
                    query=dict(query=source['parameters']['query'],size=1,format='json')
                    url='https://rest.uniprot.org/uniprotkb/search'
                    last=None
                    for i in range(4):
                        try:
                            with requests.Session() as session:
                                session.trust_env=i%2==0
                                resp=session.get(url,params=query,timeout=(10,45));resp.raise_for_status()
                                assert resp.headers['X-Total-Results']=='0' and resp.json()['results']==[]
                            break
                        except (requests.RequestException,KeyError,AssertionError) as err:last=err
                    else:raise RuntimeError(f'Unresolved empty UniProtKB export for {tax}') from last
                    freeze(target,dict(query=query,url=url,total=0,release=resp.headers.get('X-UniProt-Release')))
                assert load(target)['total']==0
                counts[str(tax)]=dict(reviewed=0,eligible_by_name=0,sha256=sha256(path),independent_zero_sha256=sha256(target))
        return allowed,counts
    with patch.object(lab,'metabolic_accessions',accessions):lab.run()


if __name__=='__main__':main()
