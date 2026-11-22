"""Create a private CPU-checked native environment; never mutate shared packages."""
import json
import pathlib
import subprocess
import sys
import venv

root=pathlib.Path(__file__).resolve().parents[1]
assert root.name=='conformation_gating_native_20261011'
env=root/'native_venv'
if env.exists():raise SystemExit('Refuse to replace an existing environment')
parent_python='/public/home/hpc8205250602/proteinvlm_smoke/.venv/bin/python'
parent_site=subprocess.check_output([parent_python,'-c','import sysconfig;print(sysconfig.get_path("purelib"))'],text=True).strip()
assert parent_site.startswith('/public/home/hpc8205250602/proteinvlm_smoke/.venv/')
venv.EnvBuilder(with_pip=True).create(env)
python=str(env/'bin/python')
site=pathlib.Path(subprocess.check_output([python,'-c','import sysconfig;print(sysconfig.get_path("purelib"))'],text=True).strip())
assert site.is_relative_to(env)
# A read-only import path for existing Torch/CUDA packages; no shared file edited.
(site/'benchmark_parent_environment.pth').write_text(parent_site+'\n')
wheels=sorted((root/'resources/prot2chat/wheels_cp311_linux').glob('*.whl'))
subprocess.run([python,'-m','pip','install','--no-index','--no-deps','--ignore-installed',*(str(p) for p in wheels)],check=True)
probe='import json,sys,torch,transformers,peft,accelerate,biotite,numpy; from transformers import AutoModelForCausalLM,AutoTokenizer; print(json.dumps({"python":sys.version,"torch":torch.__version__,"transformers":transformers.__version__,"peft":peft.__version__,"accelerate":accelerate.__version__,"biotite":biotite.__version__,"numpy":numpy.__version__,"cuda_visible":torch.cuda.is_available()}))'
output=subprocess.check_output([python,'-c',probe],text=True)
record={'status':'CPU_IMPORT_CHECK_PASSED','environment':str(env),'parent_site_read_only':parent_site,
        'versions':json.loads(output.strip().splitlines()[-1]),'GPU_inference_performed':False}
(root/'native_environment.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record),flush=True)
