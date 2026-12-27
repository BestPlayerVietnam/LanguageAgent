"""Run the fixed deployment recipes directly on the same train inputs."""
import os
import sys
import time
import json
import argparse
from hashlib import sha256
from pathlib import Path
from importlib.metadata import version

from experiments.ascend_extension import BASE_FILES, EXTRA_FILES, EXTRA, config, prepare
from experiments.ascend_boundaries import CACHE_SHA, MODELS, ROOT, VIEW_SHA, Runner, get_inputs, write

GEMMA = EXTRA[0]
PROFILES = {GEMMA: ('p02', 'graph', 0),
            MODELS[0]: ('p03', 'mtp', 1),
            MODELS[1]: ('p03', 'mtp', 3),
            MODELS[2]: ('p03', 'mtp', 1)}
FILES = BASE_FILES + EXTRA_FILES + ('experiments/ascend_fixed.py', 'docs/ascend-fixed.md')


def file_list(name):
    return FILES + (('experiments/ascend_gemma.py',) if name == GEMMA else ())


def fixed(name):
    series, profile, draft = PROFILES[name]
    values = config(name, profile, 1)
    if draft == 1:
        values['speculative_config']['num_speculative_tokens'] = 1
        values['compilation_config']['cudagraph_capture_sizes'] = [2, 16, 24]
    return values


def validate(spec, selection, series):
    name = spec['name']
    expected, profile, draft = PROFILES[name]
    assert series == expected and spec['profile'] == profile
    assert spec['engine'] == fixed(name)
    assert selection == {'basis': 'fixed-profile', 'profile': profile, 'draft_tokens': draft}
    assert spec['devices'] == [spec['device']]
    assert spec['runtime']['draft_tokens'] == draft
    assert 'FULL_DECODE_ONLY' in spec['runtime']['graph']
    assert spec['runtime']['compilation'] != '0'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=tuple(PROFILES))
    parser.add_argument('device', type=int, choices=range(16))
    args = parser.parse_args()
    if not __debug__:
        parser.error('Assertions required')
    model = args.model
    devices = [args.device]
    series, profile, draft = PROFILES[model]
    path = ROOT/series/model
    source = Path(os.environ['LA_MODELS'])/model
    raw = (source/'download.manifest.json').read_bytes()
    fingerprint = sha256(raw).hexdigest()
    assert (source/'VERIFIED').read_text().strip() == fingerprint
    assert json.loads(raw)['model'].split('/')[-1] == model
    if draft:
        idx = json.loads((source/'model.safetensors.index.json').read_bytes())
        assert any('mtp.' in k for k in idx['weight_map'])
    inputs, observations = get_inputs()
    prepare(model, devices, profile)
    path.mkdir(parents=True, exist_ok=False)
    spec = dict(name=model, device=devices[0], devices=devices, profile=profile,
                selection='fixed-profile', engine=fixed(model), manifest=fingerprint,
                packages={p:version(p) for p in ('vllm','vllm-ascend','torch-npu','transformers')},
                code={f:sha256(Path(f).read_bytes()).hexdigest() for f in file_list(model)},
                seed=42, temperature=0, thinking=False, inputs=[VIEW_SHA,CACHE_SHA])
    selection = dict(basis='fixed-profile', profile=profile, draft_tokens=draft)
    write(path/'selection.json', selection)
    write(path/'launch.json', spec)
    from vllm import LLM
    print('loading', model, devices, profile, flush=True)
    t = time.monotonic()
    llm = LLM(model=str(source), **fixed(model))
    cfg = llm.llm_engine.vllm_config
    spec['runtime'] = dict(graph=str(cfg.compilation_config.cudagraph_mode),
                           compilation=str(cfg.compilation_config.mode),
                           draft_tokens=getattr(cfg.speculative_config,'num_speculative_tokens',0),
                           startup_s=time.monotonic()-t)
    print('runtime', spec['runtime'], flush=True)
    validate(spec, selection, series)
    write(path/'protocol.json', spec)
    runner = Runner(path, llm)
    for pos in range(0,len(inputs),8):
        runner.run_group(inputs[pos:pos+8], observations, pos)
    write(path/'complete.json', {'n':len(inputs), 'calls':len(runner.answers)})
    print('DONE', model, flush=True)


if __name__ == '__main__' and sys.argv[1:2] == [GEMMA]:
    os.environ['LA_GEMMA_BF16'] = '1'
if __name__ in ('__main__', '__mp_main__') and os.environ.get('LA_GEMMA_BF16') == '1':
    from experiments.ascend_gemma import GemmaFinder, MODULE, ATTN
    if MODULE in sys.modules or ATTN in sys.modules:
        raise RuntimeError('Gemma guard must be installed before importing Ascend')
    sys.meta_path.insert(0, GemmaFinder())

if __name__ == '__main__':
    main()
