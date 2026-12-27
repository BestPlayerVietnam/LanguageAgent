"""Additional model runs and synthetic engine checks for the frozen boundary pilot."""
import argparse
import importlib.metadata
import json
import os
import re
import statistics
import subprocess
import time
from hashlib import sha256
from pathlib import Path

from experiments import boundaries as b
from experiments.ascend_boundaries import (
    CACHE_SHA, ENGINE, MODELS, ROOT, Runner, VIEW_SHA, get_inputs, write,
)

EXTRA = ('gemma-4-E4B-it', 'Qwen3.5-27B')
PROFILES = ('eager', 'graph', 'mtp')
PROBE_ROOT = ROOT / 'engine-checks'
BASE_FILES = ('experiments/ascend_boundaries.py', 'experiments/boundaries.py',
              'experiments/term_tools.py', 'docs/ascend-boundaries.md')
EXTRA_FILES = ('experiments/ascend_extension.py', 'docs/ascend-extension.md')


def config(name, profile, tp):
    if name not in MODELS + EXTRA or profile not in PROFILES:
        raise ValueError('Unknown model or engine')
    if tp != (2 if name == EXTRA[1] else 1):
        raise ValueError('Wrong tensor parallel size')
    if profile == 'mtp' and not name.startswith('Qwen3.5-'):
        raise ValueError('MTP requires the Qwen head')
    spec = dict(ENGINE, tensor_parallel_size=tp, gpu_memory_utilization=0.82 if tp > 1 else 0.60)
    if name == EXTRA[0]:
        del spec['mamba_ssm_cache_dtype']
    if profile != 'eager':
        spec['enforce_eager'] = False
        sizes = [1, 2, 4, 8, 12]
        if profile == 'mtp':
            sizes = [1, 4, 8, 12, 16, 24, 32, 40, 48]
            spec['speculative_config'] = dict(method='qwen3_5_mtp', num_speculative_tokens=3)
        spec['compilation_config'] = dict(cudagraph_capture_sizes=sizes, cudagraph_mode='FULL_DECODE_ONLY')
    return spec


def synthetic():
    # Generated examples only. No corpus, annotations, predictions or tools.
    cases = (
        'Серебристая сфера раскачивается в прозрачном баке при постоянной скорости вращения стола .',
        'В учебном макете измеряют разность температур двух пластин с помощью пары тонких датчиков .',
        'Стенд позволяет менять наклон зеркала и регистрировать положение блика на матовом экране .',
        'При охлаждении воды в трубке меняется скорость перемещения окрашенной капли вдоль шкалы .',
    )
    items = {}
    for j, text in enumerate(cases):
        view = dict(id=f'fixture-{j}', tokens=text.split())
        draft = [(1, 2), (4, 6), (9, 10)]
        hints = [dict(id=0, phrases=[[0, 2]]), dict(id=2, phrases=[[8, 10]])]
        for kind, q in [('tags', b.tag_query(view)), ('query', b.action_query(view, draft)),
                        ('spans', b.edit_query(view, draft, hints))]:
            items[(j, kind)] = (view['id'], q)
    return items


def benchmark(folder, engine, spec):
    requests = synthetic()
    trials = []
    begin = time.monotonic()
    for trial in range(4):
        runner = Runner(folder / f'pass-{trial}', engine)
        start = time.monotonic()
        result = runner.batch(requests)
        elapsed = time.monotonic() - start
        outputs = []
        for (i, kind), (_, rec) in result.items():
            b.parse(rec, kind)
            outputs.append(rec['output'])
        trials.append(dict(elapsed=elapsed, tokens=sum(r['tokens'] for _, r in result.values()),
                           signature=b.digest(outputs)))
    timings = [t['elapsed'] for t in trials[1:]]
    record = dict(model=spec['name'], profile=spec['profile'], engine=spec['engine'],
                  weights=spec['manifest'], code=spec['code'], packages=spec['packages'],
                  devices=spec['devices'], runtime=spec['runtime'], probe_sha=b.digest(list(requests.values())),
                  trials=trials, seconds=statistics.median(timings),
                  stable=len({t['signature'] for t in trials}) == 1,
                  total_s=time.monotonic()-begin)
    write(folder/'timing.json', record)
    print('BENCHMARK', spec['name'], spec['profile'], record['seconds'], record['stable'],
          trials[0]['signature'], flush=True)


def choose(records):
    base = records['eager']
    eligible = []
    for mode, other in records.items():
        assert other['profile'] == mode
        for key in ('model', 'weights', 'probe_sha', 'code', 'packages'):
            assert other[key] == base[key]
        if mode != 'eager' and 'FULL_DECODE_ONLY' not in other['runtime']['graph']:
            continue
        if mode == 'mtp' and other['runtime']['draft_tokens'] != 3:
            continue
        if other['stable'] and other['trials'][0]['signature'] == base['trials'][0]['signature']:
            eligible.append(mode)
    # A variable reference cannot establish an equivalent acceleration.
    if not base['stable']:
        return 'eager'
    return min(eligible, key=lambda mode: (records[mode]['seconds'], PROFILES.index(mode)))


def parse_devices(value):
    devices = [int(x) for x in value.split(',')]
    if len(set(devices)) != len(devices) or any(x not in range(16) for x in devices):
        raise ValueError('Invalid devices')
    return devices


def prepare(model, devices, profile):
    for card in {x//2 for x in devices}:
        idle = subprocess.check_output(['npu-smi', 'info'], text=True, timeout=30)
        if not re.search(r'No running processes found in NPU\s+'+str(card)+r'\s*\|', idle):
            raise RuntimeError(f'Physical NPU {card} busy')
    cache = Path('.local/engine-cache') / model / profile
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.update(ASCEND_RT_VISIBLE_DEVICES=','.join(map(str,devices)),
        VLLM_WORKER_MULTIPROC_METHOD='spawn', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1',
        MKL_NUM_THREADS='1', VLLM_USE_MODELSCOPE='false', VLLM_NO_USAGE_STATS='1',
        DO_NOT_TRACK='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        TOKENIZERS_PARALLELISM='false', VLLM_CACHE_ROOT=str((cache/'vllm').resolve()),
        TRITON_CACHE_DIR=str((cache/'triton').resolve()), VLLM_LOGGING_LEVEL='INFO',
        VLLM_DISABLE_COMPILE_CACHE='0', VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS='30')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=('probe','pilot'))
    parser.add_argument('model', choices=MODELS+EXTRA)
    parser.add_argument('devices')
    parser.add_argument('profile', choices=PROFILES)
    parser.add_argument('series')
    args = parser.parse_args()
    if not __debug__ or not re.fullmatch('[a-z0-9-]+', args.series):
        parser.error('Invalid run or assertions disabled')
    name, profile = args.model, args.profile
    devices = parse_devices(args.devices)
    engine_cfg = config(name, profile, len(devices))
    model = Path(os.environ['LA_MODELS'])/name
    manifest = json.loads((model/'download.manifest.json').read_bytes())
    fp = sha256((model/'download.manifest.json').read_bytes()).hexdigest()
    assert manifest['model'].split('/')[-1] == name and (model/'VERIFIED').read_text().strip() == fp
    if profile == 'mtp':
        index = json.loads((model/'model.safetensors.index.json').read_bytes())
        assert any('mtp.' in k for k in index['weight_map'])
    probe = args.task == 'probe'
    records = {}
    if probe:
        folder = PROBE_ROOT/args.series/name/profile
    else:
        assert name in EXTRA and args.series != 'p01'
        folder = ROOT/args.series/name
        for mode in PROFILES:
            path = PROBE_ROOT/args.series/name/mode/'timing.json'
            if path.exists():
                records[mode] = json.loads(path.read_bytes())
        assert choose(records) == profile and records[profile]['weights'] == fp
        assert records[profile]['devices'] == devices
        views, cache = get_inputs()
    prepare(name, devices, profile)
    folder.mkdir(parents=True, exist_ok=False)
    spec = dict(name=name, manifest=fp, profile=profile, devices=devices, device=devices[0],
                engine=engine_cfg, packages={pkg: importlib.metadata.version(pkg) for pkg in
                    ('vllm','vllm-ascend','torch-npu','transformers')},
                code={f:sha256(Path(f).read_bytes()).hexdigest() for f in BASE_FILES+EXTRA_FILES},
                seed=42, temperature=0, thinking=False,
                inputs=[] if probe else [VIEW_SHA, CACHE_SHA])
    if not probe:
        for key in ('engine','packages','code'):
            assert records[profile][key] == spec[key]
        write(folder/'selection.json', records)
    write(folder/'launch.json', spec)
    from vllm import LLM
    print('loading', name, devices, profile, flush=True)
    t = time.monotonic()
    llm = LLM(model=str(model), **json.loads(json.dumps(engine_cfg)))
    cfg = llm.llm_engine.vllm_config
    runtime = dict(graph=str(cfg.compilation_config.cudagraph_mode),
                   compilation=str(cfg.compilation_config.mode),
                   draft_tokens=getattr(cfg.speculative_config,'num_speculative_tokens',0),
                   startup_s=time.monotonic()-t)
    print('runtime', runtime, flush=True)
    spec['runtime'] = runtime
    write(folder/'protocol.json', spec)
    if probe:
        benchmark(folder, llm, spec)
        return
    for key in ('graph','compilation','draft_tokens'):
        assert runtime[key] == records[profile]['runtime'][key]
    runner = Runner(folder, llm)
    for pos in range(0,len(views),8):
        runner.run_group(views[pos:pos+8],cache,pos)
    write(folder/'complete.json', {'n':len(views),'calls':len(runner.answers)})
    print('DONE', name, flush=True)


if __name__ == '__main__':
    main()
