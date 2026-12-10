"""Supervised Fine-Tuning (SFT) V3 with QLoRA & Completion-Only Loss Masking for POMDP Policy LLMs."""

import json
import math
from pathlib import Path
from typing import Any, Dict, List

from src.stages.stage2_pomdp_planner import Stage2POMDPPlanner


class LoRASFTTrainer:
    """Trains LoRA V3 adapters strictly on assistant JSON decisions using Unified V3 ChatML format."""

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        train_cfg = config.get("training", {})
        plan_cfg = config.get("pomdp_planner", {})

        self.base_model_path = str(
            plan_cfg.get("llm_model_name_or_path", "Qwen/Qwen2.5-3B-Instruct")
        )
        self.output_dir = str(plan_cfg.get("lora_adapter_path", "artifacts/lora_adapter_v3"))
        self.sft_dataset_path = str(
            train_cfg.get("sft_output_path", "artifacts/sft_pomdp_dataset_v3.jsonl")
        )
        self.lora_r = int(train_cfg.get("lora_r", 16))
        self.lora_alpha = int(train_cfg.get("lora_alpha", 32))
        self.lora_dropout = float(train_cfg.get("lora_dropout", 0.05))
        self.learning_rate = float(train_cfg.get("learning_rate", 2e-4))
        self.num_train_epochs = int(train_cfg.get("num_train_epochs", 3))
        self.batch_size = int(train_cfg.get("per_device_train_batch_size", 2))
        self.grad_accum = int(train_cfg.get("gradient_accumulation_steps", 8))
        self.max_seq_length = int(train_cfg.get("max_seq_length", 2560))

    def load_sft_records(self) -> List[Dict[str, Any]]:
        path = Path(self.sft_dataset_path)
        if not path.exists():
            raise FileNotFoundError(f"SFT dataset not found at: {path}")
        records: List[Dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        return records

    def train(self, hf_token: str | None = None) -> Dict[str, Any]:
        records = self.load_sft_records()
        is_local = Path(self.base_model_path).exists()
        if not is_local and "/" not in self.base_model_path:
            return {
                "status": "skipped_no_base_model",
                "base_model_path": self.base_model_path,
                "num_sft_records_ready": len(records),
            }

        import torch
        from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            Trainer,
            TrainingArguments,
        )

        tokenizer = AutoTokenizer.from_pretrained(
            self.base_model_path,
            local_files_only=is_local,
            trust_remote_code=True,
            token=hf_token,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

        use_cuda = torch.cuda.is_available()
        use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
        compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

        if use_cuda:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=True,
            )
            model = AutoModelForCausalLM.from_pretrained(
                self.base_model_path,
                local_files_only=is_local,
                quantization_config=bnb_config,
                device_map={"": 0},
                trust_remote_code=True,
                token=hf_token,
            )
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        else:
            model = AutoModelForCausalLM.from_pretrained(
                self.base_model_path,
                local_files_only=is_local,
                trust_remote_code=True,
                token=hf_token,
            )

        model.config.use_cache = False

        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.lora_r,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
        )
        peft_model = get_peft_model(model, peft_config)

        eos_str = tokenizer.eos_token or "<|im_end|>"

        class _CompletionOnlyPOMDPDataset(torch.utils.data.Dataset):
            def __init__(self, items: List[Dict[str, Any]], tok: Any, max_len: int) -> None:
                self.samples: List[Dict[str, List[int]]] = []
                self.trimmed = 0
                self.skipped = 0
                for rec in items:
                    messages = Stage2POMDPPlanner.build_unified_chat_messages(
                        utterance=str(rec.get("utterance", "")),
                        context=rec.get("context") or {},
                        conversation_history=rec.get("conversation_history") or [],
                        pruned_schemas=rec.get("pruned_schemas") or [],
                        step_history=rec.get("history_so_far") or [],
                        step_idx=int(rec.get("step_idx", 1)),
                    )
                    prompt_str = tok.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                    comp_str = json.dumps(rec.get("target") or {}, ensure_ascii=False) + eos_str

                    prompt_ids = tok(prompt_str, add_special_tokens=False)["input_ids"]
                    comp_ids = tok(comp_str, add_special_tokens=False)["input_ids"]

                    if len(prompt_ids) + len(comp_ids) > max_len:
                        allowed_p = max_len - len(comp_ids)
                        if allowed_p < 256:
                            self.skipped += 1
                            continue
                        tail_keep = min(400, allowed_p // 2)
                        head_keep = allowed_p - tail_keep
                        prompt_ids = prompt_ids[:head_keep] + prompt_ids[-tail_keep:]
                        self.trimmed += 1

                    input_ids = prompt_ids + comp_ids
                    labels = ([-100] * len(prompt_ids)) + comp_ids
                    self.samples.append({
                        "input_ids": input_ids,
                        "attention_mask": [1] * len(input_ids),
                        "labels": labels,
                    })

            def __len__(self) -> int:
                return len(self.samples)

            def __getitem__(self, idx: int) -> Dict[str, List[int]]:
                return self.samples[idx]

        pad_id = int(tokenizer.pad_token_id)

        def dynamic_collate_fn(batch: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
            max_b_len = max(len(x["input_ids"]) for x in batch)
            max_b_len = ((max_b_len + 7) // 8) * 8
            input_ids, attn_masks, labels = [], [], []
            for x in batch:
                pad_n = max_b_len - len(x["input_ids"])
                input_ids.append(x["input_ids"] + [pad_id] * pad_n)
                attn_masks.append(x["attention_mask"] + [0] * pad_n)
                labels.append(x["labels"] + [-100] * pad_n)
            return {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attn_masks, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
            }

        dataset = _CompletionOnlyPOMDPDataset(records, tokenizer, self.max_seq_length)
        out_dir = Path(self.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        total_steps = max(1, math.ceil(len(dataset) / (self.batch_size * self.grad_accum)) * self.num_train_epochs)
        warmup_steps = max(10, int(0.05 * total_steps))

        training_args = TrainingArguments(
            output_dir=str(out_dir),
            num_train_epochs=self.num_train_epochs,
            per_device_train_batch_size=self.batch_size,
            gradient_accumulation_steps=self.grad_accum,
            learning_rate=self.learning_rate,
            warmup_steps=warmup_steps,
            lr_scheduler_type="cosine",
            fp16=use_cuda and not use_bf16,
            bf16=use_bf16,
            gradient_checkpointing=use_cuda,
            optim="paged_adamw_8bit" if use_cuda else "adamw_torch",
            logging_steps=10,
            save_strategy="epoch",
            save_total_limit=2,
            report_to=[],
            remove_unused_columns=False,
        )

        trainer = Trainer(
            model=peft_model,
            args=training_args,
            train_dataset=dataset,
            data_collator=dynamic_collate_fn,
        )
        trainer.train()
        peft_model.save_pretrained(str(out_dir))
        tokenizer.save_pretrained(str(out_dir))

        return {
            "status": "completed",
            "adapter_saved_to": str(out_dir),
            "num_sft_records": len(dataset),
            "trimmed_records": dataset.trimmed,
            "skipped_overlength": dataset.skipped,
        }
