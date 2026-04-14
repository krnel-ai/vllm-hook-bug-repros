#!/usr/bin/env -S -- uv run --script
# /// script
# requires-python = ">=3.13"
# dependencies = [
#     # Requires CUDA on Linux
#     "vllm-hook-plugins ; sys_platform == 'linux'",
#     "vllm>=0.19.0 ; sys_platform == 'linux'",
#     #"vllm==0.19.1rc1.dev36 ; sys_platform == 'linux'",
#     "safetensors>=0.7.0",
#     "hf-transfer",
#     "transformers==4.56.1",
#     "ipython",
#     "requests",
#     "lorem-text",
#     "pandas",
# ]
# [tool.uv.sources]
# vllm-hook-plugins = { git = "https://github.com/IBM/vLLM-Hook/", subdirectory = "vllm_hook_plugins/" }
# ///

from collections import defaultdict
import json
import os
from lorem_text import lorem

#os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"

from time import time
import multiprocessing as mp
import torch
import random
import requests
from pathlib import Path
import pandas as pd

mp.set_start_method("spawn", force=True)
os.environ["VLLM_USE_V1"] = "1"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

from vllm_hook_plugins import HookLLM

if __name__ == "__main__":

    cache_dir = "./cache/"
    model = "Qwen/Qwen2.5-3B-Instruct"
    model_config_json_path = Path(cache_dir) / "model_config.json"
    model_config_json = {
        "model_info": {
            "name": model
        },
        "hidden_states": {
            "layers": [15, 20, 30],
            "mode": "last_token"
        }
    }
    model_config_json_path.parent.mkdir(parents=True, exist_ok=True)
    model_config_json_path.write_text(json.dumps(model_config_json))

    llm = HookLLM(
        model=model,
        worker_name="probe_hidden_states",
        analyzer_name="hidden_states",
        config_file=str(model_config_json_path),
        download_dir=cache_dir,
        gpu_memory_utilization=0.7,
        max_model_len=20480,
        trust_remote_code=True,
        dtype=torch.float16,
        enable_prefix_caching=False,
        enable_hook=True,
        tensor_parallel_size=1,
    )


    def measure_performance(count):
        test_cases = [
            lorem.words(10)
            for _ in range(count)
        ]
        start = time()
        result = llm.generate(test_cases, temperature=0.0, max_tokens=10)
        stats = llm.analyze(analyzer_spec={"reduce": "none"})
        return time() - start

    results = {}
    coefs = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 3.0, 4.0, 5.0]
    coefs = [octave * coef for octave in [100, 1000, 10000] for coef in coefs]
    for count in coefs:
        count = int(count)
        duration = measure_performance(count)
        print(f"Count: {count}, Duration: {duration:.2f} seconds")
        results[count] = duration

    df = pd.DataFrame(list(results.items()), columns=["Count", "Duration"])
    print(df)
