"""Offline pilot, public training inputs only. No optimizer, target feedback, or API."""
import argparse
import importlib.metadata
import json
import os
import re
import subprocess
import time
from pathlib import Path
from hashlib import sha256

from experiments import boundaries as b
from experiments.term_tools import DocumentTools

ROOT = Path('runs/ascend-boundaries')
MODELS = ('Qwen3.5-2B','Qwen3.5-4B','Qwen3.5-9B')
VIEW_SHA = 'a1127fd1c1e90273d8683e9c8d7b9d683f003a0234bbfcca919a73a87d196295'
CACHE_SHA = 'd9b236db5226eccd984a26b08190ad0bd0bb768e372c3e2f3efedb6077d5399c'
ENGINE = dict(tensor_parallel_size=1,max_model_len=16384,max_num_seqs=12,
              max_num_batched_tokens=1024, dtype='bfloat16',mamba_ssm_cache_dtype='float32',
              enforce_eager=True,trust_remote_code=False,language_model_only=True,
              gpu_memory_utilization=0.55,seed=42,enable_prefix_caching=False)


def write(p, data):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:
        json.dump(data,f,ensure_ascii=False)


def get_inputs():
    v, k = [json.loads((ROOT/'inputs'/(a+'.json')).read_bytes()) for a in ('views','klan')]
    if b.digest(v)!=VIEW_SHA or b.digest(k)!=CACHE_SHA:
        raise ValueError('Input manifest mismatch')
    assert all(set(x)=={'id','tokens'} for x in v) and len(v)==len(k)==79
    return v,k


class Runner:
    def __init__(self, path, llm):
        self.path,self.llm=path,llm
        self.answers={}
        self.serial=0

    def batch(self, requests):
        from vllm import SamplingParams
        from vllm.sampling_params import StructuredOutputsParams
        pending={}
        keys={}
        for tag,(uid,query) in requests.items():
            key=b.digest([uid,query])
            keys[tag]=key
            if key not in self.answers:
                pending[key]=(uid,query)
        if pending:
            self.serial+=1
            params=[SamplingParams(temperature=0,seed=42,max_tokens=4096,
                       structured_outputs=StructuredOutputsParams(regex=q['regex']))
                    for uid,q in pending.values()]
            t=time.monotonic()
            output=self.llm.chat([q['messages'] for uid,q in pending.values()],
                    sampling_params=params,chat_template_kwargs={'enable_thinking':False},
                    use_tqdm=False)
            elapsed=round(time.monotonic()-t,3)
            for (key,(uid,q)), response in zip(pending.items(),output,strict=True):
                result=response.outputs[0]
                rec={**q, 'id':uid,'output':result.text,'finish':result.finish_reason,
                     'prompt_tokens':len(response.prompt_token_ids),'tokens':len(result.token_ids),
                     'batch':self.serial}
                write(self.path/'raw'/(key+'.json'),rec)
                self.answers[key]=rec
            print('batch',self.serial,len(pending),'calls',elapsed,'seconds',flush=True)
        return {tag:(key,self.answers[key]) for tag,key in keys.items()}

    def run_group(self, views, cache, start):
        rows=[{'id':v['id'],'refs':{},'failed':{},'pred':{},'sets':{},'shown':{}}
              for v in views]
        def resolve(i,arm,item,key):
            row=rows[i]
            ref,rec=item
            row['refs'][arm]=ref
            try:
                raw=b.parse(rec,key)
                if key=='query':
                    return b.choices(raw)
                if key=='tags':
                    ans=b.decode_tags(raw)
                else:
                    ans=b.decode_edits(views[i],row['pred']['direct'],raw)
                DocumentTools.from_public(views[i],ans)
                row['pred'][arm]=ans
            except ValueError as ex:
                row['failed'][arm]=str(ex)
        initial=self.batch({i:(v['id'],b.tag_query(v)) for i,v in enumerate(views)})
        actions={}
        for i,v in enumerate(views):
            resolve(i,'direct',initial[i],'tags')
            draft=rows[i]['pred'].get('direct')
            if draft:
                actions[i]=(v['id'],b.action_query(v,draft))
        asked=self.batch(actions)
        requests={}
        for i,(v,row) in enumerate(zip(views,rows)):
            draft=row['pred'].get('direct')
            if draft is None:
                continue
            chosen=resolve(i,'action',asked[i],'query') if draft else []
            sets=b.target_sets(v['id'],len(draft),chosen or [])
            if chosen is None:
                for arm in ('chosen','random','rewrite'):
                    del sets[arm]
            row['sets']=sets
            tool=DocumentTools.from_public(v,draft)
            for arm,ids in sets.items():
                observations=tool.phrase_rows(ids,cache[v['id']]['spans']) if ids else []
                row['shown'][arm]=sum(len(x['phrases']) for x in observations)
                if not draft and arm!='rewrite':
                    row['pred'][arm]=[]
                    continue
                q=b.edit_query(v,draft,observations,rewrite=(arm=='rewrite'))
                requests[(i,arm)]=(v['id'],q)
        results=self.batch(requests)
        for (i,arm),answer in results.items():
            resolve(i,arm,answer,'tags' if arm=='rewrite' else 'spans')
        for i,row in enumerate(rows):
            for arm in b.ARMS:
                if arm not in row['pred']:
                    row['failed'].setdefault(arm,'upstream')
            write(self.path/'rows'/f'{start+i:03d}.json',row)
        print('finished',start+len(views),'of 79; raw',len(self.answers),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('model',choices=MODELS)
    parser.add_argument('device',type=int,choices=range(16))
    parser.add_argument('series')
    args=parser.parse_args()
    if not re.fullmatch('[a-z0-9-]+',args.series):
        raise ValueError('bad series')
    name,dev=args.model,args.device
    path=ROOT/args.series/name
    folder=Path(os.environ['LA_MODELS'])/name
    fp=sha256((folder/'download.manifest.json').read_bytes()).hexdigest()
    assert (folder/'VERIFIED').read_text().strip()==fp
    views,cache=get_inputs()
    idle=subprocess.check_output(['npu-smi','info'],text=True,timeout=30)
    assert re.search(r'No running processes found in NPU\s+'+str(dev//2)+r'\s*\|',idle)
    path.mkdir(parents=True,exist_ok=False)
    os.environ.update(ASCEND_RT_VISIBLE_DEVICES=str(dev),VLLM_WORKER_MULTIPROC_METHOD='spawn',
        OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
        VLLM_USE_MODELSCOPE='false',VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1',
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
        VLLM_CACHE_ROOT=str(Path('.local/vllm-cache').resolve()),
        TRITON_CACHE_DIR=str(Path('.local/triton-cache-bf16').resolve()),
        VLLM_LOGGING_LEVEL='INFO',VLLM_DISABLE_COMPILE_CACHE='1',
        VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS='30')
    spec={'name':name,'engine':ENGINE,'manifest':fp,'device':dev,
          'packages':{p:importlib.metadata.version(p) for p in
                      ('vllm','vllm-ascend','torch-npu','transformers')},
          'code':{str(p):sha256(p.read_bytes()).hexdigest() for p in
                  [Path(__file__),Path(b.__file__),Path('experiments/term_tools.py'),
                   Path('docs/ascend-boundaries.md')]},
          'inputs':[VIEW_SHA,CACHE_SHA],'seed':42,'temperature':0,'thinking':False}
    write(path/'protocol.json',spec)
    from vllm import LLM
    print('starting',name,dev,flush=True)
    runner=Runner(path,LLM(model=str(folder),**ENGINE))
    for pos in range(0,len(views),8):
        runner.run_group(views[pos:pos+8],cache,pos)
    write(path/'complete.json',{'n':len(views),'calls':len(runner.answers)})
    print('DONE',name,flush=True)


if __name__=='__main__':
    main()
