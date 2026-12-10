"""Stage 2: State-Grounded POMDP Policy Planner with Unified ChatML & Expected Utility."""

import inspect
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.modules.dynamic_schema_pruner import APP_ALIASES
from src.modules.schema_pruner import SchemaPruner
from src.utils.pomdp_types import (
    ActionType,
    BeliefState,
    POMDPAction,
    ToolSpec,
    UtilityEstimate,
)
from src.utils.token_budget import TokenBudgetManager

UNIFIED_SYSTEM_PROMPT = (
    "Bạn là LifeMate AI Agent hướng tác vụ tiếng Việt theo mô hình POMDP. "
    "Hãy phân tích khẩu lệnh, lịch sử hội thoại, ngữ cảnh thiết bị, lược đồ công cụ khả dụng "
    "và lịch sử thực thi để xuất ra DUY NHẤT một đối tượng JSON hành động tiếp theo "
    "(CALL_TOOL, ASK_MISSING, hoặc TERMINATE)."
)

SMART_HOME_TOOL_TYPES: Dict[str, Tuple[str, ...]] = {
    "smart_home.light_set": ("light", "lamp"),
    "smart_home.fan_set": ("fan",),
    "smart_home.climate_set": ("climate", "ac", "air_conditioner"),
    "smart_home.switch_set": ("switch", "plug", "socket"),
    "smart_home.curtain_set": ("curtain", "blind"),
}


class Stage2POMDPPlanner:
    """Computes POMDP action decisions over BeliefState b_k via Unified ChatML LLM and Utility Grounding."""

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        plan_cfg = config.get("pomdp_planner", {})
        hw_cfg = config.get("hardware_constraints", {})

        self.model_name_or_path = str(
            plan_cfg.get("llm_model_name_or_path", "Qwen/Qwen2.5-3B-Instruct")
        )
        self.lora_adapter_path = str(plan_cfg.get("lora_adapter_path", "artifacts/lora_adapter"))
        self.backend = str(plan_cfg.get("backend", "heuristic_or_hf"))
        self.max_new_tokens = int(plan_cfg.get("max_new_tokens", 220))
        self.max_prompt_tokens = int(plan_cfg.get("max_prompt_tokens", 2048))
        self.use_heuristic_fallback = bool(plan_cfg.get("use_heuristic_fallback", True))
        self.info_gain_read_bonus = float(plan_cfg.get("info_gain_read_bonus", 0.35))
        self.missing_param_ask_threshold = float(
            plan_cfg.get("missing_param_ask_threshold", 0.70)
        )

        self.token_budget = TokenBudgetManager(
            max_context_tokens=int(hw_cfg.get("max_context_tokens", 16384)),
            safe_prompt_tokens=int(hw_cfg.get("safe_prompt_tokens", 12288)),
            reserved_generation_tokens=self.max_new_tokens,
        )
        self._schema_serializer = SchemaPruner()

        self._llm_model = None
        self._llm_tokenizer = None
        self._eos_token_ids: List[int] = []
        self._llm_load_attempted = False

    @staticmethod
    def _norm(text: str) -> str:
        return unicodedata.normalize("NFC", str(text).strip())

    @staticmethod
    def format_conversation_history(
        history: List[Dict[str, Any]], max_turns: int = 4
    ) -> List[Dict[str, Any]]:
        compact: List[Dict[str, Any]] = []
        for turn in (history or [])[-max_turns:]:
            if not isinstance(turn, dict):
                continue
            entry: Dict[str, Any] = {}
            if turn.get("role"):
                entry["role"] = str(turn["role"])
            txt = turn.get("content") or turn.get("text") or turn.get("audio_text")
            if txt:
                entry["text"] = unicodedata.normalize("NFC", str(txt).strip())[:180]
            if turn.get("tool_calls"):
                entry["tool_calls"] = turn["tool_calls"]
            if turn.get("tool_results"):
                entry["tool_results"] = [
                    Stage2POMDPPlanner.compact_observation_result(r, max_items=4)
                    for r in turn["tool_results"]
                ]
            if entry:
                compact.append(entry)
        return compact

    @staticmethod
    def compact_observation_result(res: Any, max_items: int = 6) -> Any:
        if not isinstance(res, dict):
            return res
        out: Dict[str, Any] = {}
        for k, v in res.items():
            if isinstance(v, list):
                trimmed = []
                for item in v[:max_items]:
                    if isinstance(item, dict):
                        trimmed.append({
                            ik: (iv[:75] if isinstance(iv, str) and len(iv) > 75 else iv)
                            for ik, iv in item.items()
                        })
                    else:
                        trimmed.append(item)
                out[k] = trimmed
            elif isinstance(v, str) and len(v) > 160:
                out[k] = v[:160]
            else:
                out[k] = v
        return out

    @classmethod
    def build_unified_chat_messages(
        cls,
        utterance: str,
        context: Dict[str, Any],
        conversation_history: List[Dict[str, Any]],
        pruned_schemas: List[Dict[str, Any]],
        step_history: List[Dict[str, Any]],
        step_idx: int,
    ) -> List[Dict[str, str]]:
        """Single unified ChatML prompt template shared identically by SFT Training and Inference."""
        installed_raw = context.get("installed_apps")
        if isinstance(installed_raw, dict):
            installed_apps = list(installed_raw.keys())
        elif isinstance(installed_raw, list):
            installed_apps = [str(x) for x in installed_raw]
        else:
            installed_apps = []

        ctx_clean = {
            "current_time": context.get("current_time"),
            "timezone": context.get("timezone", "Asia/Ho_Chi_Minh"),
            "location": context.get("location") or context.get("current_location"),
            "user_profile": context.get("user_profile") or {},
            "installed_apps": installed_apps,
        }
        conv_hist = cls.format_conversation_history(conversation_history, max_turns=4)
        user_content = (
            f"Khẩu lệnh: {utterance}\n"
            f"Lịch sử hội thoại trước đó: {json.dumps(conv_hist, ensure_ascii=False)}\n"
            f"Ngữ cảnh: {json.dumps(ctx_clean, ensure_ascii=False)}\n"
            f"Lược đồ công cụ khả dụng: {json.dumps(pruned_schemas, ensure_ascii=False)}\n"
            f"Lịch sử thực thi đến bước hiện tại: {json.dumps(step_history, ensure_ascii=False)}\n"
            f"Bước quyết định: {step_idx}"
        )
        return [
            {"role": "system", "content": UNIFIED_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

    def attach_loaded_llm(self, model: Any, tokenizer: Any) -> None:
        """Allow external scripts (e.g. Colab evaluator) to inject a pre-loaded FP16/merged model."""
        self._llm_model = model
        self._llm_tokenizer = tokenizer
        self._llm_load_attempted = True
        self._eos_token_ids = self._collect_eos_ids(tokenizer)

    @staticmethod
    def _collect_eos_ids(tokenizer: Any) -> List[int]:
        eos_ids: List[int] = []
        if tokenizer.eos_token_id is not None:
            eos_ids.append(int(tokenizer.eos_token_id))
        for tok_s in ("<|im_end|>", "<|endoftext|>"):
            tid = tokenizer.convert_tokens_to_ids(tok_s)
            if isinstance(tid, int) and tid >= 0 and tid not in eos_ids:
                eos_ids.append(tid)
        return eos_ids

    def _lazy_init_llm(self) -> None:
        if self._llm_load_attempted or self.backend == "heuristic_only":
            return
        self._llm_load_attempted = True

        model_src = self.model_name_or_path
        is_local = Path(model_src).exists()
        if not is_local and "/" not in model_src:
            return

        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

            tok = AutoTokenizer.from_pretrained(
                model_src, local_files_only=is_local, trust_remote_code=True
            )
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token

            vram_gb = (
                torch.cuda.get_device_properties(0).total_memory / 1e9
                if torch.cuda.is_available()
                else 0.0
            )
            dtype_kw = (
                "dtype"
                if "dtype" in inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
                else "torch_dtype"
            )

            if torch.cuda.is_available() and vram_gb >= 11.0:
                model = AutoModelForCausalLM.from_pretrained(
                    model_src,
                    local_files_only=is_local,
                    **{dtype_kw: torch.float16},
                    device_map={"": 0},
                    trust_remote_code=True,
                )
                lora_path = Path(self.lora_adapter_path)
                if lora_path.exists() and (lora_path / "adapter_config.json").exists():
                    peft_m = PeftModel.from_pretrained(model, str(lora_path), is_trainable=False)
                    model = peft_m.merge_and_unload()
            elif torch.cuda.is_available():
                bnb = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                )
                model = AutoModelForCausalLM.from_pretrained(
                    model_src,
                    local_files_only=is_local,
                    quantization_config=bnb,
                    device_map="auto",
                    trust_remote_code=True,
                )
                lora_path = Path(self.lora_adapter_path)
                if lora_path.exists() and (lora_path / "adapter_config.json").exists():
                    model = PeftModel.from_pretrained(model, str(lora_path), is_trainable=False)
            else:
                model = AutoModelForCausalLM.from_pretrained(
                    model_src, local_files_only=is_local, trust_remote_code=True
                )

            model.eval()
            if hasattr(model, "generation_config") and model.generation_config is not None:
                model.generation_config.do_sample = False
                for attr in ("temperature", "top_p", "top_k"):
                    if hasattr(model.generation_config, attr):
                        setattr(model.generation_config, attr, None)

            self._llm_model = model
            self._llm_tokenizer = tok
            self._eos_token_ids = self._collect_eos_ids(tok)
        except Exception:
            self._llm_model = None
            self._llm_tokenizer = None

    def _build_step_history_dicts(self, belief_state: BeliefState, max_items: int = 6) -> List[Dict[str, Any]]:
        history_so_far: List[Dict[str, Any]] = []
        for s in belief_state.steps[-5:]:
            if s.was_committed_to_env:
                history_so_far.append({
                    "step_idx": s.step_idx,
                    "tool_call": {"name": s.action.tool_name, "arguments": s.action.arguments},
                    "tool_result": self.compact_observation_result(s.observation.result, max_items=max_items),
                })
            elif not s.observation.ok:
                history_so_far.append({
                    "step_idx": s.step_idx,
                    "rejected_call": {"name": s.action.tool_name, "arguments": s.action.arguments},
                    "validation_error": str(s.observation.error or "")[:140],
                })
        return history_so_far

    def build_step_prompt(
        self,
        belief_state: BeliefState,
        pruned_tools: List[ToolSpec],
        few_shot_examples: List[Dict[str, Any]],
        step_idx: int,
    ) -> Dict[str, Any]:
        schemas_list = [
            self._schema_serializer.to_compact_json(t, compact_descriptions=True)
            for t in pruned_tools
        ]
        step_history = self._build_step_history_dicts(belief_state, max_items=6)
        ctx_dict = {
            "current_time": belief_state.current_time,
            "timezone": belief_state.timezone,
            "location": belief_state.current_location,
            "user_profile": belief_state.user_profile,
            "installed_apps": belief_state.installed_apps,
        }
        messages = self.build_unified_chat_messages(
            utterance=belief_state.normalized_utterance,
            context=ctx_dict,
            conversation_history=belief_state.conversation_history,
            pruned_schemas=schemas_list,
            step_history=step_history,
            step_idx=step_idx,
        )
        return {
            "system_prompt": messages[0]["content"],
            "user_prompt": messages[1]["content"],
            "messages": messages,
            "schemas": schemas_list,
            "step_history": step_history,
            "context": ctx_dict,
        }

    def _generate_with_llm(
        self, belief_state: BeliefState, prompt_bundle: Dict[str, Any], step_idx: int
    ) -> Optional[POMDPAction]:
        self._lazy_init_llm()
        if self._llm_model is None or self._llm_tokenizer is None:
            return None

        try:
            import torch
            from transformers import StoppingCriteria, StoppingCriteriaList

            tok = self._llm_tokenizer

            class _BalancedJSONStop(StoppingCriteria):
                def __init__(self, prompt_len: int) -> None:
                    self.prompt_len = prompt_len

                def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
                    gen_ids = input_ids[0, self.prompt_len :]
                    if gen_ids.shape[0] < 6:
                        return False
                    txt = tok.decode(gen_ids, skip_special_tokens=True)
                    start = txt.find("{")
                    if start == -1:
                        return False
                    depth, in_str, esc = 0, False, False
                    for ch in txt[start:]:
                        if in_str:
                            if esc:
                                esc = False
                            elif ch == "\\":
                                esc = True
                            elif ch == '"':
                                in_str = False
                        else:
                            if ch == '"':
                                in_str = True
                            elif ch == "{":
                                depth += 1
                            elif ch == "}":
                                depth -= 1
                                if depth == 0:
                                    return True
                    return False

            chosen_schemas = list(prompt_bundle["schemas"])
            chosen_hist = list(prompt_bundle["step_history"])
            ctx_dict = prompt_bundle["context"]

            def _encode_messages(sc_list: List[Dict[str, Any]], h_list: List[Dict[str, Any]]) -> Dict[str, Any]:
                msgs = self.build_unified_chat_messages(
                    utterance=belief_state.normalized_utterance,
                    context=ctx_dict,
                    conversation_history=belief_state.conversation_history,
                    pruned_schemas=sc_list,
                    step_history=h_list,
                    step_idx=step_idx,
                )
                txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                return tok(txt, return_tensors="pt")

            # Co giãn schema để bảo toàn 100% Lịch sử & Bước quyết định ở cuối prompt
            inputs = _encode_messages(chosen_schemas, chosen_hist)
            while inputs["input_ids"].shape[1] > self.max_prompt_tokens and len(chosen_schemas) > 4:
                non_meta = [s for s in chosen_schemas if s.get("name") != "sys.ask_missing_info"]
                meta_s = [s for s in chosen_schemas if s.get("name") == "sys.ask_missing_info"]
                chosen_schemas = non_meta[:-2] + meta_s
                inputs = _encode_messages(chosen_schemas, chosen_hist)

            if inputs["input_ids"].shape[1] > self.max_prompt_tokens:
                chosen_hist = self._build_step_history_dicts(belief_state, max_items=2)[-2:]
                inputs = _encode_messages(chosen_schemas, chosen_hist)

            prompt_len = int(inputs["input_ids"].shape[1])
            if torch.cuda.is_available():
                inputs = {k: v.to(self._llm_model.device) for k, v in inputs.items()}

            stop_criteria = StoppingCriteriaList([_BalancedJSONStop(prompt_len)])
            with torch.inference_mode():
                outputs = self._llm_model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    num_beams=1,
                    repetition_penalty=1.05,
                    use_cache=True,
                    eos_token_id=self._eos_token_ids or tok.eos_token_id,
                    pad_token_id=tok.eos_token_id,
                    stopping_criteria=stop_criteria,
                )

            gen_ids = outputs[0][prompt_len:]
            raw_output = tok.decode(gen_ids, skip_special_tokens=True).strip()
            del inputs, outputs, gen_ids
            return self.parse_llm_json_output(raw_output)
        except Exception:
            return None

    @classmethod
    def parse_llm_json_output(cls, raw_output: str) -> Optional[POMDPAction]:
        """Extract first valid JSON object using non-greedy raw_decode with safe brace recovery."""
        if not raw_output:
            return None
        decoder = json.JSONDecoder()
        data = None

        for m in re.finditer(r"\{", raw_output):
            try:
                obj, _ = decoder.raw_decode(raw_output, m.start())
                if isinstance(obj, dict):
                    data = obj
                    break
            except Exception:
                continue

        if data is None:
            start = raw_output.find("{")
            if start != -1:
                frag = raw_output[start:].strip().rstrip(",")
                for suffix in ("}", "}}", '"}', '"}}'):
                    try:
                        obj = json.loads(frag + suffix)
                        if isinstance(obj, dict):
                            data = obj
                            break
                    except Exception:
                        continue

        if not isinstance(data, dict):
            return None

        # Bỏ qua trường hợp ảo giác chép lại context {"current_time": ...}
        if "current_time" in data and "action_type" not in data and "tool_name" not in data:
            return None

        act_str = str(data.get("action_type", "CALL_TOOL")).upper()
        tool_name = data.get("tool_name") or data.get("name")
        args = data.get("arguments") or {}
        thought = str(data.get("thought", ""))

        if act_str == "TERMINATE" or not tool_name:
            return POMDPAction(action_type=ActionType.TERMINATE, thought=thought)
        if act_str == "ASK_MISSING" or tool_name == "sys.ask_missing_info":
            return POMDPAction(
                action_type=ActionType.ASK_MISSING,
                tool_name="sys.ask_missing_info",
                arguments=dict(args) if isinstance(args, dict) else {},
                thought=thought,
            )
        return POMDPAction(
            action_type=ActionType.CALL_TOOL,
            tool_name=unicodedata.normalize("NFC", str(tool_name)),
            arguments=dict(args) if isinstance(args, dict) else {},
            thought=thought,
        )

    @staticmethod
    def _resolve_tool_name(name: str, tools_map: Dict[str, ToolSpec]) -> Optional[str]:
        if name in tools_map:
            return name
        if "." in name:
            prefix, rest = name.split(".", 1)
            cand = f"{APP_ALIASES.get(prefix, prefix)}.{rest}"
            if cand in tools_map:
                return cand
        return None

    def sanitize_action(
        self, action: Optional[POMDPAction], tools_map: Dict[str, ToolSpec]
    ) -> Optional[POMDPAction]:
        if action is None or action.action_type == ActionType.TERMINATE:
            return action

        if action.action_type == ActionType.ASK_MISSING or action.tool_name == "sys.ask_missing_info":
            args = dict(action.arguments or {})
            raw_target = str(args.get("tool_name") or "").strip()
            raw_params = args.get("params")
            if isinstance(raw_params, str):
                raw_params = [raw_params]
            elif not isinstance(raw_params, list):
                raw_params = []

            target_tool = self._resolve_tool_name(raw_target, tools_map)
            if not target_tool or target_tool == "sys.ask_missing_info":
                return None

            spec = tools_map[target_tool]
            valid_props = set((spec.parameters.get("properties") or {}).keys())
            clean_params = [p for p in raw_params if isinstance(p, str) and p in valid_props]
            if not clean_params:
                clean_params = list(spec.required_params) or (
                    list(spec.one_of_groups[0]) if spec.one_of_groups else []
                )
            if not clean_params:
                return None
            return POMDPAction(
                action_type=ActionType.ASK_MISSING,
                tool_name="sys.ask_missing_info",
                arguments={"tool_name": target_tool, "params": clean_params},
                thought=action.thought,
            )

        resolved = self._resolve_tool_name(action.tool_name or "", tools_map)
        if not resolved:
            return None
        spec = tools_map[resolved]
        props = spec.parameters.get("properties") or {}
        clean_args: Dict[str, Any] = {}
        for k, v in (action.arguments or {}).items():
            if k not in props or v is None:
                continue
            p_type = props[k].get("type") if isinstance(props[k], dict) else None
            if p_type == "integer" and isinstance(v, (str, float)):
                try:
                    v = int(float(v))
                except Exception:
                    continue
            elif p_type == "number" and isinstance(v, str):
                try:
                    v = float(v)
                except Exception:
                    continue
            elif p_type == "boolean" and isinstance(v, str):
                lv = v.strip().lower()
                if lv in ("true", "1", "yes"):
                    v = True
                elif lv in ("false", "0", "no"):
                    v = False
            elif p_type == "array" and isinstance(v, str):
                v = [v]
            clean_args[k] = v

        return POMDPAction(
            action_type=ActionType.CALL_TOOL,
            tool_name=resolved,
            arguments=clean_args,
            thought=action.thought,
        )

    def _match_entity_from_belief(
        self,
        xref_target: str,
        belief_state: BeliefState,
        utterance_lower: str,
        tool_name: str = "",
    ) -> List[Dict[str, Any]]:
        candidates: List[Dict[str, Any]] = []
        if xref_target in belief_state.known_entities:
            candidates.extend(belief_state.known_entities[xref_target])
        short_key = xref_target.split(".")[-1]
        if short_key in belief_state.known_entities and not candidates:
            candidates.extend(belief_state.known_entities[short_key])
        if not candidates:
            app_prefix = xref_target.split(".")[0]
            for k, items in belief_state.known_entities.items():
                if k.startswith(f"{app_prefix}."):
                    candidates.extend(items)

        # Khóa chặt loại thiết bị cho các hàm smart_home.*_set
        allowed_types = SMART_HOME_TOOL_TYPES.get(tool_name)
        if allowed_types:
            typed_cands = []
            for ent in candidates:
                e_type = str(ent.get("type") or "").lower()
                e_id = str(ent.get("id") or ent.get("device_id") or "").lower()
                if e_type in allowed_types or any(e_id.startswith(p) for p in allowed_types):
                    typed_cands.append(ent)
            candidates = typed_cands

        if not candidates:
            return []

        clues = belief_state.extracted_clues
        target_room = clues.get("room")
        target_floor = clues.get("floor")
        target_recipient = (
            clues.get("recipient_name") or clues.get("recipient_relation_or_name") or ""
        ).lower()

        scored: List[Tuple[float, Dict[str, Any]]] = []
        for ent in candidates:
            score = 0.0
            ent_name = str(ent.get("name") or ent.get("title") or ent.get("label") or "").lower()
            ent_room = str(ent.get("room") or "").lower()
            ent_floor = ent.get("floor")
            ent_rel = str(ent.get("relation") or "").lower()

            if ent_name and ent_name in utterance_lower:
                score += 3.0
            if target_room:
                if ent_room == target_room.lower() or target_room.lower() in ent_name:
                    score += 2.5
                elif ent_room and ent_room != target_room.lower():
                    score -= 2.0
            if target_floor is not None and ent_floor is not None:
                score += 2.5 if int(ent_floor) == int(target_floor) else -2.0
            if target_recipient:
                if target_recipient in (ent_name, ent_rel) or target_recipient in ent_name:
                    score += 3.0
            scored.append((score, ent))

        scored.sort(key=lambda x: -x[0])
        if any(w in utterance_lower for w in ("tất cả", "hết", "toàn bộ")):
            positives = [item for sc, item in scored if sc > 0.0]
            if positives:
                return positives

        best_score, best_ent = scored[0]
        if best_score > 0.0 or len(candidates) == 1:
            return [best_ent]
        return []

    def _synthesize_grounded_arguments(
        self,
        tool_spec: ToolSpec,
        belief_state: BeliefState,
    ) -> Tuple[Dict[str, Any], List[str], bool]:
        args: Dict[str, Any] = {}
        utterance = belief_state.normalized_utterance
        lower = utterance.lower()
        clues = belief_state.extracted_clues
        props = tool_spec.parameters.get("properties") or {}
        needs_read_first = False

        for param_name, xref_target in tool_spec.xref_params.items():
            matched_entities = self._match_entity_from_belief(
                xref_target, belief_state, lower, tool_name=tool_spec.name
            )
            if not matched_entities:
                if not belief_state.get_valid_ids_for_xref(xref_target):
                    needs_read_first = True
                continue

            for ent in matched_entities:
                cand_id = str(ent.get("id") or ent.get(param_name) or "")
                if not cand_id:
                    continue
                already_called = any(
                    s.was_committed_to_env
                    and s.observation.ok
                    and s.action.tool_name == tool_spec.name
                    and s.action.arguments.get(param_name) == cand_id
                    for s in belief_state.steps
                )
                if not already_called:
                    args[param_name] = cand_id
                    break

        for prop_name, prop_def in props.items():
            if prop_name in args or not isinstance(prop_def, dict):
                continue
            p_lower = prop_name.lower()
            enums = prop_def.get("enum") or []

            if p_lower in ("power", "state", "status") and "power" in clues:
                val = clues["power"]
                if not enums or val in enums:
                    args[prop_name] = val
            elif p_lower in ("temperature", "temp") and "temperature" in clues:
                args[prop_name] = int(clues["temperature"])
            elif p_lower == "mode":
                if "ac_mode" in clues and (not enums or clues["ac_mode"] in enums):
                    args[prop_name] = clues["ac_mode"]
                elif "cool" in enums and any(w in lower for w in ("điều hòa", "máy lạnh", "ac")):
                    args[prop_name] = "cool"
            elif p_lower in ("brightness", "level", "volume") and "percentage_value" in clues:
                args[prop_name] = int(clues["percentage_value"])
            elif p_lower in ("from", "pickup", "origin", "from_address", "pickup_address"):
                if "pickup_address" in clues:
                    args[prop_name] = clues["pickup_address"]
                elif belief_state.current_location:
                    args[prop_name] = belief_state.current_location
            elif p_lower in ("to", "destination", "dest", "to_address", "dropoff_address", "address"):
                if "destination_address" in clues:
                    args[prop_name] = clues["destination_address"]
            elif p_lower in ("time", "datetime", "remind_at", "alarm_time", "start_time"):
                if "resolved_time_iso" in clues:
                    args[prop_name] = clues["resolved_time_iso"]
            elif p_lower in ("amount", "money", "value") and "amount" in clues:
                args[prop_name] = clues["amount"]
            elif p_lower in ("title", "content", "message", "note", "subject"):
                if "reminder_title" in clues:
                    args[prop_name] = clues["reminder_title"]

            hist_key = f"history_{prop_name}"
            if prop_name not in args and hist_key in clues:
                args[prop_name] = clues[hist_key]

        missing: List[str] = []
        for req in tool_spec.required_params:
            if req not in args or args[req] is None or args[req] == "":
                missing.append(req)
        for group in tool_spec.one_of_groups:
            if group and not any(g in args and args[g] not in (None, "") for g in group):
                for g in group:
                    if g not in missing:
                        missing.append(g)

        return args, missing, needs_read_first

    def _select_tool_matches_for_utterance(
        self, pruned_tools: List[ToolSpec], belief_state: BeliefState
    ) -> List[ToolSpec]:
        lower = belief_state.normalized_utterance.lower()
        clues = belief_state.extracted_clues
        candidate_apps = set(belief_state.candidate_apps)

        scored: List[Tuple[float, ToolSpec]] = []
        for spec in pruned_tools:
            if spec.is_meta:
                continue
            if candidate_apps and spec.app not in candidate_apps:
                continue

            score = 0.0
            t_name = spec.name.lower()

            # Chặn fallback tự gọi hàm phá hủy nếu khẩu lệnh không có từ khóa xóa/hủy
            if any(w in t_name for w in ("delete", "remove", "cancel")) and not any(
                w in lower for w in ("xóa", "hủy", "huỷ", "bỏ", "dừng")
            ):
                continue

            if spec.app == "smart_home":
                dev_types = clues.get("device_types") or []
                if ("ac" in dev_types or "temperature" in clues) and ("climate" in t_name or "ac" in t_name):
                    score += 4.0
                if "light" in dev_types and "light" in t_name:
                    score += 4.0
                if "fan" in dev_types and "fan" in t_name and not any(
                    neg in lower for neg in ("quạt thì không", "quạt khỏi", "quạt đừng", "không cần bật quạt")
                ):
                    score += 4.0
                if "curtain" in dev_types and "curtain" in t_name:
                    score += 4.0

            if spec.app == "ride_hailing" and any(w in lower for w in ("đặt xe", "book xe", "gọi xe", "đón tôi")):
                if "book" in t_name or "quotes" in t_name:
                    score += 4.5
            if spec.app == "alarm" and any(w in lower for w in ("báo thức", "alarm")):
                if "create" in t_name or "update" in t_name:
                    score += 4.0
            if spec.app == "reminders" and "nhắc" in lower:
                if "create" in t_name:
                    score += 4.0
            if spec.app == "banking" and any(w in lower for w in ("chuyển tiền", "chuyển khoản", "chuyển cho")):
                if "transfer" in t_name:
                    score += 4.0
            if spec.app == "bill_payment" and any(w in lower for w in ("hóa đơn", "tiền điện", "tiền nước", "tiền mạng", "thanh toán")):
                if "pay" in t_name or "list_bills" in t_name:
                    score += 4.0
            if spec.app == "music" and any(w in lower for w in ("playlist", "bài hát", "nhạc")):
                if "play" in t_name:
                    score += 3.5

            for word in re.findall(r"\w+", spec.description.lower()):
                if len(word) > 2 and word in lower:
                    score += 0.35

            if score > 0.0:
                scored.append((score, spec))

        scored.sort(key=lambda x: -x[0])
        return [spec for _, spec in scored]

    def _compute_pomdp_utility_decision(
        self,
        belief_state: BeliefState,
        pruned_tools: List[ToolSpec],
    ) -> POMDPAction:
        if belief_state.is_out_of_scope_likely:
            return POMDPAction(
                action_type=ActionType.TERMINATE,
                thought="Out-of-Scope: Không có ứng dụng cài đặt.",
                utility_score=1.0,
            )

        tools_by_app: Dict[str, List[ToolSpec]] = {}
        for t in pruned_tools:
            tools_by_app.setdefault(t.app, []).append(t)

        ranked_tools = self._select_tool_matches_for_utterance(pruned_tools, belief_state)
        estimates: List[UtilityEstimate] = []

        for rank_idx, spec in enumerate(ranked_tools):
            base_goal_align = max(0.2, 1.0 - rank_idx * 0.12)

            if spec.is_read:
                if spec.name in belief_state.observed_read_tools:
                    continue
                estimates.append(
                    UtilityEstimate(
                        candidate_action=POMDPAction(
                            action_type=ActionType.CALL_TOOL,
                            tool_name=spec.name,
                            arguments={},
                            thought=f"Gọi công cụ đọc '{spec.name}' để quan sát môi trường.",
                        ),
                        goal_alignment=base_goal_align * 0.6,
                        information_gain=self.info_gain_read_bonus,
                        schema_validity_prob=1.0,
                    )
                )
                continue

            args, missing_params, needs_read_first = self._synthesize_grounded_arguments(
                spec, belief_state
            )
            already_executed = any(
                s.was_committed_to_env
                and s.observation.ok
                and s.action.tool_name == spec.name
                and s.action.arguments == args
                for s in belief_state.steps
            )
            if already_executed:
                continue

            if needs_read_first:
                for xref_target in spec.xref_params.values():
                    ref_app = xref_target.split(".")[0]
                    for r_spec in tools_by_app.get(ref_app, []):
                        if r_spec.is_read and r_spec.name not in belief_state.observed_read_tools:
                            estimates.append(
                                UtilityEstimate(
                                    candidate_action=POMDPAction(
                                        action_type=ActionType.CALL_TOOL,
                                        tool_name=r_spec.name,
                                        arguments={},
                                        thought=f"Đọc '{r_spec.name}' để lấy ID '{xref_target}' trước khi gọi '{spec.name}'.",
                                    ),
                                    goal_alignment=base_goal_align,
                                    information_gain=self.info_gain_read_bonus + 0.5,
                                    schema_validity_prob=1.0,
                                )
                            )
                continue

            if not missing_params:
                estimates.append(
                    UtilityEstimate(
                        candidate_action=POMDPAction(
                            action_type=ActionType.CALL_TOOL,
                            tool_name=spec.name,
                            arguments=args,
                            thought=f"Thực thi '{spec.name}' với tham số đã kiểm chứng.",
                        ),
                        goal_alignment=base_goal_align + 0.4,
                        information_gain=0.1,
                        schema_validity_prob=1.0,
                    )
                )
            elif not belief_state.asked_missing_info and not belief_state.executed_write_tools:
                estimates.append(
                    UtilityEstimate(
                        candidate_action=POMDPAction(
                            action_type=ActionType.ASK_MISSING,
                            tool_name="sys.ask_missing_info",
                            arguments={"tool_name": spec.name, "params": missing_params},
                            thought=f"Thiếu tham số {missing_params} cho '{spec.name}'.",
                        ),
                        goal_alignment=self.missing_param_ask_threshold,
                        information_gain=0.25,
                        schema_validity_prob=1.0,
                    )
                )

        if not estimates:
            return POMDPAction(
                action_type=ActionType.TERMINATE,
                thought="Hoàn tất toàn bộ tác vụ hoặc không còn hành động khả thi.",
                utility_score=1.0,
            )

        estimates.sort(key=lambda e: -e.total_utility)
        best = estimates[0]
        best.candidate_action.utility_score = round(best.total_utility, 4)
        return best.candidate_action

    def plan_next_action(
        self,
        belief_state: BeliefState,
        pruned_tools: List[ToolSpec],
        few_shot_examples: Optional[List[Dict[str, Any]]] = None,
        step_idx: int = 1,
    ) -> POMDPAction:
        if belief_state.is_out_of_scope_likely and not belief_state.candidate_apps:
            return POMDPAction(
                action_type=ActionType.TERMINATE,
                thought="Out-of-scope: no installed apps.",
                utility_score=1.0,
            )

        tools_map = {t.name: t for t in pruned_tools}
        prompt_bundle = self.build_step_prompt(
            belief_state=belief_state,
            pruned_tools=pruned_tools,
            few_shot_examples=few_shot_examples or [],
            step_idx=step_idx,
        )

        llm_action = self._generate_with_llm(belief_state, prompt_bundle, step_idx)
        llm_action = self.sanitize_action(llm_action, tools_map)

        if llm_action is not None:
            if llm_action.action_type == ActionType.CALL_TOOL:
                dup = any(
                    s.was_committed_to_env
                    and s.observation.ok
                    and s.action.tool_name == llm_action.tool_name
                    and s.action.arguments == llm_action.arguments
                    for s in belief_state.steps
                )
                if dup:
                    return POMDPAction(action_type=ActionType.TERMINATE, thought="Tránh lặp lệnh đã chạy.")
            return llm_action

        if not self.use_heuristic_fallback:
            return POMDPAction(action_type=ActionType.TERMINATE, thought="Pure LLM mode: không parse được JSON.")

        return self._compute_pomdp_utility_decision(
            belief_state=belief_state,
            pruned_tools=pruned_tools,
        )
