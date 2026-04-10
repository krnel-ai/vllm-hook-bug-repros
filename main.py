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
# ]
# [tool.uv.sources]
# vllm-hook-plugins = { git = "https://github.com/IBM/vLLM-Hook/", subdirectory = "vllm_hook_plugins/" }
# ///

from collections import defaultdict
import json
import os
#os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"

import multiprocessing as mp
import torch
import random
import requests
from pathlib import Path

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
        max_model_len=2048,
        trust_remote_code=True,
        dtype=torch.float16,
        enable_prefix_caching=False,
        enable_hook=True,
        tensor_parallel_size=1,
    )


    test_cases = []
    for line in requests.get("https://www.gutenberg.org/cache/epub/11/pg11.txt").text.splitlines():
        line = line.strip()
        if len(line) > 5:
            test_cases.append(line)
    test_cases = test_cases * 8

    embeddings_in_order = []
    embeddings = defaultdict(lambda: defaultdict(list))
    random.shuffle(test_cases)
    result = llm.generate(test_cases, temperature=0.0, max_tokens=10)
    stats = llm.analyze(analyzer_spec={"reduce": "none"})
    for i, output in enumerate(result):
        for layer_name, tensors in sorted(stats["hidden_states"].items()):
            cur_embedding = tensors[i].cpu()
            prompt = output.prompt
            print(cur_embedding)
            if len(embeddings[layer_name][prompt]) > 0:
                prev = embeddings[layer_name][prompt][0]
                distance = torch.norm(cur_embedding - prev)
                print(f"Distance: {distance}")
            embeddings[layer_name][prompt].append(cur_embedding)
            embeddings_in_order.append((layer_name, prompt, cur_embedding))

    embeddings = {layer: {prompt: torch.stack(tensors) for prompt, tensors in prompts.items()} for layer, prompts in embeddings.items()}

    torch.save({"embeddings": embeddings,
                "embeddings_in_order": embeddings_in_order}, "embeddings.pt")

    # with open("output.txt", "w") as f:
    #     print("=" * 50, file=f)
    #     result = llm.generate(test_cases, temperature=0.0, max_tokens=10)
    #     stats = llm.analyze(analyzer_spec={"reduce": "none"})
    #     import pickle; pickle.dump(stats, open("stats.pkl", "wb"))
    #     import IPython; IPython.embed()
    #     for i, output in enumerate(result.outputs):
    #         print(f"\nPrompt: '{output.prompt}'", file=f)
    #         print(f"Generated: '{output[0].outputs[0].text.strip()}'", file=f)
    #         for layer_name, tensors in sorted(stats["hidden_states"].items()):
    #             t = tensors[i]
    #             print(f"  {layer_name}: shape={tuple(t.shape)}, norm={torch.norm(t.float()):.4f}", file=f)

    #     llm.llm_engine.reset_prefix_cache()

    #     print("=" * 50, file=f)
    #     print("Batch processing examples...", file=f)
    #     result = llm.generate(test_cases, temperature=0.0, max_tokens=10)
    #     stats = llm.analyze(analyzer_spec={"reduce": "norm"})

    #     for i, prompt in enumerate(test_cases):
    #         print(f"\nPrompt [{i}]: '{prompt}'", file=f)
    #         for layer_name, norms in sorted(stats["hidden_states"].items()):
    #             print(f"  {layer_name}: norm={norms[i]:.4f}", file=f)
