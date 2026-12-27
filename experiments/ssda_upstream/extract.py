"""Rebuild the small SSDA-NER subset from the authors' immutable revision, offline."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys

REV = '5c93de3032e3e593fb746ed2becd03c6c4d0f30a'
OUT = Path(__file__).resolve().parent
paths = {}


def original(name):
    key = 'src/maner/' + name if name != 'LICENSE' else name
    raw = subprocess.check_output(['git', '-C', sys.argv[1], 'show', REV+':'+key])
    paths[key] = hashlib.sha256(raw).hexdigest()
    return raw.decode('utf-8-sig').replace('\r\n', '\n')


def save(name, value):
    (OUT/name).write_bytes((value.rstrip()+'\n').encode('utf-8'))


def functions(source, names):
    found = {f.name: ast.get_source_segment(source, f) for f in ast.parse(source).body
             if isinstance(f, ast.FunctionDef) and f.name in names}
    return '\n\n\n'.join(found[k] for k in names)


if __name__ == '__main__':
    save('LICENSE', original('LICENSE'))
    save('types.py', original('core/types.py'))
    save('schema.py', original('core/schema.py'))
    save('conflict.py', original('orchestrator/conflict.py').replace('from maner.core.types', 'from .types'))
    save('candidates.py', '''from typing import Any

from .types import CandidateSet, Mention, Span


''' + functions(original('orchestrator/pipeline.py'), ['_next_aug_index', '_merge_candidate_set_with_mentions'])
         + '\n\n\n' + functions(original('agents/adjudicator_agent.py'), ['_mentions_to_candidate', '_mention_payload']).replace('from maner.core.types', 'from .types'))
    src = original('agents/verifier.py').split('    def _llm_verify(')[0]
    src = src.replace('from maner.core.', 'from .').replace('from .prompting import PromptManager\n', '')
    src = src.replace('from maner.llm.client import LLMClient', 'LLMClient = PromptManager = Any')
    src = src.replace('self.use_llm = use_llm', 'if use_llm:\n            raise ValueError("Offline verifier only")\n        self.use_llm = False')
    save('verifier.py', src)
    save('origin.json', json.dumps(dict(repository='https://github.com/MrHoux/SSDA-NER',
                                       revision=REV, sha256=paths), indent=2, sort_keys=True))
