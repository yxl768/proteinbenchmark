import ast
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import torch
from cluster.e6_continue_20261113 import restore_verified_adapter, sha

ROOT=Path(__file__).resolve().parents[1]


class ContinuationTests(unittest.TestCase):
    def test_training_ast_unchanged(self):
        trees=[ast.parse((ROOT/'cluster'/name).read_text()) for name in ('e6_train_20261111.py','e6_continue_20261113.py')]
        functions=[{n.name:n for n in ast.walk(t) if isinstance(n,(ast.FunctionDef,ast.ClassDef))} for t in trees]
        for name in ('LoRA','encode','forward','schedule','move_input','prompt','target','adapter_digest'):
            self.assertEqual(ast.dump(functions[0][name]),ast.dump(functions[1][name]),name)
        loops=[next(n for n in ast.walk(t) if isinstance(n,ast.For) and ast.unparse(n.target)=='(step, examples)') for t in trees]
        self.assertEqual(ast.dump(loops[0]),ast.dump(loops[1]))

    def test_verified_checkpoint_restoration_and_tamper_rejection(self):
        module=torch.nn.Module()
        module.a=torch.nn.Parameter(torch.arange(6,dtype=torch.float32).reshape(2,3))
        module.b=torch.nn.Parameter(torch.arange(8,dtype=torch.float32).reshape(4,2))
        adapters={'module':module}
        def digest():
            h=hashlib.sha256()
            for name,m in adapters.items():
                for key in ('a','b'):h.update(name.encode()+key.encode()+getattr(m,key).detach().numpy().tobytes())
            return h.hexdigest()
        with TemporaryDirectory() as td:
            path=Path(td)/'adapter.pt'
            torch.save({'module':{k:getattr(module,k).detach().clone() for k in ('a','b')}},path)
            receipt=dict(checkpoint_sha256=sha(path),final_adapter_sha256=digest())
            with torch.no_grad():module.a.zero_();module.b.zero_()
            self.assertNotEqual(digest(),receipt['final_adapter_sha256'])
            restore_verified_adapter(torch,adapters,path,receipt,digest)
            self.assertEqual(digest(),receipt['final_adapter_sha256'])
            bad=dict(receipt,final_adapter_sha256='0'*64)
            with self.assertRaisesRegex(AssertionError,'parameter digest'):
                restore_verified_adapter(torch,adapters,path,bad,digest)
            path.write_bytes(path.read_bytes()+b'corruption')
            with self.assertRaisesRegex(AssertionError,'file hash'):
                restore_verified_adapter(torch,adapters,path,receipt,digest)


if __name__=='__main__':unittest.main()
