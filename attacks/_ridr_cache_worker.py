
import os, sys, json
sys.path.insert(0, "/ssd/guorui/AAAI/detection_benchmark/methods/ridr")
from structural_self_detector import RewriteGenerator, DynamicsTensorExtractor, build_or_load_cache
L3="/ssd/guorui/.cache/modelscope/hub/models/LLM-Research/Meta-Llama-3-8B-Instruct"
src, out = sys.argv[1], sys.argv[2]
rew = RewriteGenerator(L3, device="cuda", max_new_tokens=512, do_sample=True,
                       prompt_style="faithful", use_chat_template=True, max_input_length=1024)
ext = DynamicsTensorExtractor(L3, device="cuda", max_length=512, map_max_tokens=512)
d = build_or_load_cache(data_path=src, cache_path=out, rewrite_generator=rew, extractor=ext,
                        max_samples=-1, rebuild=True, rewrite_batch_size=10, extract_batch_size=4)
print("CACHE_OK", out, {k: getattr(v,"shape",None) for k,v in d.items()})
