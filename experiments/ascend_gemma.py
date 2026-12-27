"""Launch the Gemma BF16 pilot with a process-local vLLM Ascend compatibility fix.

The installed Ascend wrapper unconditionally reads a quantization attribute on
an unquantized vision projection. Only this known source revision is eligible.
No files in the runtime installation or the model directory are modified.
"""
from hashlib import sha256
from importlib.machinery import PathFinder, SourceFileLoader
from pathlib import Path
import sys

MODULE = 'vllm_ascend.models.gemma4_mm'
SOURCE = 'e256c5719ed65f94c9c2628591d46630e9cedd5970851ce72b2c276b5783a6d7'
BEFORE = b'linear_method = self.vision_tower.patch_embedder.input_proj.quant_method'
AFTER = (b'linear_method = None if quant_config is None else '
         b'self.vision_tower.patch_embedder.input_proj.quant_method')


def adjust(raw):
    if sha256(raw).hexdigest() != SOURCE or raw.count(BEFORE) != 1:
        raise RuntimeError('Unexpected Ascend source version. Check the upstream implementation.')
    return raw.replace(BEFORE, AFTER)


ATTN = 'vllm_ascend.attention.attention_v1'
ATTN_SHA = 'bea4e410f797557e29cedbb495024147606e74b0e056d725194760ca69296eba'
POINT = b'        passed_value = value\n        key, value, block_size, block_table, actual_seq_lengths_kv = self._get_fia_params('
SHARED = b"""        if (self.kv_sharing_target_layer_name is not None
                and key is None and value is None
                and attn_metadata.attn_state == AscendAttentionState.PrefillNoCache):
            from copy import copy
            if self.key_cache is None or self.value_cache is None or attn_metadata.block_tables is None:
                raise RuntimeError("Missing shared Gemma KV cache")
            attn_metadata = copy(attn_metadata)
            attn_metadata.attn_state = AscendAttentionState.PrefillCacheHit
"""


def adjust_shared(raw):
    if sha256(raw).hexdigest() != ATTN_SHA or raw.count(POINT) != 1:
        raise RuntimeError('Unknown Ascend attention implementation')
    return raw.replace(POINT, SHARED + POINT)


class GemmaSource(SourceFileLoader):
    def get_code(self, fullname):
        raw = Path(self.path).read_bytes()
        source = {MODULE: adjust, ATTN: adjust_shared}[fullname](raw)
        print('Gemma BF16 guard', fullname, sha256(raw).hexdigest(), sha256(source).hexdigest(), flush=True)
        return self.source_to_code(source, self.path)


class GemmaFinder:
    @staticmethod
    def find_spec(fullname, path=None, target=None):
        if fullname not in (MODULE, ATTN):
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is None or not isinstance(spec.loader, SourceFileLoader):
            raise ImportError('Expected a local Ascend Python installation')
        spec.loader = GemmaSource(fullname, spec.origin)
        return spec


if __name__ in ('__main__', '__mp_main__'):
    # torch.multiprocessing with spawn imports this entry point as __mp_main__.
    if MODULE in sys.modules or ATTN in sys.modules:
        raise RuntimeError('Gemma module loaded before installation of the guard')
    sys.meta_path.insert(0, GemmaFinder())


if __name__ == '__main__':
    if len(sys.argv) != 6 or sys.argv[2] != 'gemma-4-E4B-it':
        raise SystemExit('Only for the Gemma E4B BF16 execution profile')
    from experiments.ascend_extension import main
    print('Gemma launcher', sha256(Path(__file__).read_bytes()).hexdigest(), flush=True)
    main()
