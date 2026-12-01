"""LoRA fine-tuning of the interactive model on turns rendered through MIST's chat turn.

`train_lora` runs in the `mist-llm-finetune` image (`docker/llm-finetune/train.Dockerfile`); it
imports its trainer stack inside the functions that train, so the module imports without it.
"""
