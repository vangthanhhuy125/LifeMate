"""Dynamic Schema Pruning Module V3: Full Installed-App Retention with Ultra-Compact Tool Signatures."""

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import yaml

from src.modules.schema_pruner import SchemaPruner
from src.utils.pomdp_types import ToolSpec

APP_ALIASES: Dict[str, str] = {
    "ride": "ride_hailing",
    "reminder": "reminders",
    "bill": "bill_payment",
    "food": "food_delivery",
    "ticket": "event_tickets",
    "ott": "chat_ott",
    "note": "notes",
    "task": "tasks",
    "contact": "contacts",
    "habit": "habit_tracker",
    "stock": "stocks",
    "gold": "gold_price",
    "fuel": "fuel_price",
    "vacuum": "robot_vacuum",
    "lock": "door_lock",
    "security": "home_security",
    "automation": "home_automation",
    "chore": "household_chores",
    "chores": "household_chores",
    "meeting": "video_meeting",
    "podcast": "podcast_radio",
    "radio": "podcast_radio",
    "package": "package_tracking",
    "subscription": "subscriptions",
    "med": "medication",
    "bike": "bike_rental",
    "transit": "public_transit",
}

DOMAIN_KEYWORDS: Dict[str, List[str]] = {
    "alarm": ["báo thức", "alarm", "gọi dậy", "đánh thức"],
    "calendar": ["lịch", "cuộc họp", "sự kiện", "lịch hẹn", "lùi lịch", "hủy lịch", "dời lịch"],
    "reminders": ["nhắc tôi", "nhắc anh", "nhắc chị", "nhắc em", "nhắc mình", "lời nhắc", "nhắc nhở", "nhắc"],
    "notes": ["ghi chú", "note", "nốt", "lưu vào ghi chú"],
    "tasks": ["việc cần làm", "task", "công việc", "deadline", "hạn chót", "hoàn thành việc", "việc"],
    "contacts": ["danh bạ", "số điện thoại", "liên hệ"],
    "phone": ["gọi điện", "gọi cho", "gọi lại", "cuộc gọi"],
    "sms": ["sms", "tin nhắn", "nhắn tin"],
    "chat_ott": ["zalo", "nhắn zalo", "gọi video", "nhóm chat", "nhắn cho"],
    "email": ["email", "mail", "thư nháp", "hộp thư", "soạn thư", "gửi thư", "thư"],
    "banking": ["ngân hàng", "tài khoản thanh toán", "tiết kiệm", "chuyển khoản", "số dư", "giao dịch", "chuyển tiền", "chuyển cho"],
    "ewallet": ["ví điện tử", "nạp tiền điện thoại", "quét qr", "trả bằng ví", "nạp ví", "chuyển ví", "ví"],
    "bill_payment": ["hóa đơn", "tiền điện", "tiền nước", "tiền mạng", "tiền truyền hình", "tự động thanh toán"],
    "smart_home": ["đèn", "quạt", "điều hòa", "máy lạnh", "công tắc", "rèm", "tầng", "phòng khách", "phòng ngủ", "phòng làm việc", "nhiệt độ"],
    "appliances": ["máy giặt", "máy lọc không khí", "máy sấy", "máy rửa bát", "thiết bị gia dụng"],
    "robot_vacuum": ["robot hút bụi", "hút bụi", "lau nhà"],
    "door_lock": ["khóa cửa", "mở khóa", "cửa chính", "cửa sau"],
    "home_security": ["camera", "an ninh", "cảnh báo an ninh", "báo động"],
    "home_automation": ["tự động hóa", "quy tắc", "kịch bản tự động", "rule"],
    "household_chores": ["việc nhà", "phân công", "dọn dẹp", "rửa bát", "đổ rác"],
    "music": ["nhạc", "bài hát", "playlist", "volume", "âm lượng"],
    "tv": ["tivi", "ti vi", "vtv", "kênh", "chương trình tivi"],
    "podcast_radio": ["podcast", "radio", "đài phát thanh", "tập podcast"],
    "weather": ["thời tiết", "mưa", "nắng", "nhiệt độ ngoài trời", "dự báo"],
    "ride_hailing": ["đặt xe", "gọi xe", "xe 4 chỗ", "xe bốn chỗ", "xe 7 chỗ", "xe bảy chỗ", "xe máy", "taxi", "ô tô", "đón tôi"],
    "food_delivery": ["đặt món", "đặt đồ ăn", "quán ăn", "bún bò", "cơm tấm", "trà sữa", "giao đồ ăn", "đơn đồ ăn"],
    "grocery": ["app đi chợ", "mua đồ ăn tươi", "đặt sữa", "trứng gà", "rau cải", "gạo"],
    "shopping_list": ["danh sách đi chợ", "danh sách mua sắm", "mua thêm vào danh sách"],
    "pantry": ["tủ bếp", "kho đồ ăn", "trong tủ", "trừ trong tủ", "còn trong tủ"],
    "ecommerce": ["đơn hàng", "trả hàng", "hoàn hàng", "mua trên sàn", "giỏ hàng"],
    "event_tickets": ["vé xem", "đêm nhạc", "hòa nhạc", "hội thảo", "triển lãm", "vở kịch", "khán đài"],
    "gold_price": ["giá vàng", "vàng sjc", "vàng nhẫn", "vàng thế giới", "mua vàng", "bán vàng"],
    "fuel_price": ["giá xăng", "giá dầu", "ron 95", "đổ xăng", "xăng"],
    "stocks": ["cổ phiếu", "mã cổ", "chứng khoán", "giá vốn", "cảnh báo giá", "danh mục"],
    "exchange_rate": ["tỷ giá", "đổi tiền", "ngoại tệ", "usd", "eur", "jpy", "đô"],
    "calculator": ["tính", "quy đổi", "đổi đơn vị", "bao nhiêu phần trăm"],
    "habit_tracker": ["thói quen", "đánh dấu hôm nay", "ghi bù", "chạy bộ", "uống nước", "tập thể dục"],
    "fitness": ["bước chân", "calo", "mục tiêu vận động", "tập luyện", "fitness"],
    "medication": ["thuốc", "uống thuốc", "đơn thuốc", "liều thuốc"],
    "learning": ["khóa học", "bài học", "học tập", "tiến độ học", "đăng ký học", "tiếng hàn", "tiếng anh", "tiếng nhật"],
    "library": ["thư viện", "mượn sách", "đặt sách", "cuốn sách", "giữ sách"],
    "video_meeting": ["họp trực tuyến", "họp online", "phòng họp", "meeting", "zoom", "meet", "tham gia họp"],
    "news": ["tin tức", "bài báo", "báo", "tin nổi bật"],
    "lottery": ["xổ số", "kết quả xổ số", "giải đặc biệt", "đài"],
    "package_tracking": ["vận đơn", "kiện hàng", "giao hàng", "mã vận đơn", "bưu kiện"],
    "subscriptions": ["gói đăng ký", "gia hạn", "hủy gói", "subscription"],
    "bike_rental": ["xe đạp", "thuê xe đạp", "trạm xe đạp"],
    "flights": ["vé máy bay", "chuyến bay", "sân bay", "hạ cánh", "cất cánh", "bay đi", "bay vào", "bay ra", "check in"],
    "train_bus_tickets": ["vé tàu", "vé xe khách", "ga hà nội", "chuyến tàu", "tàu hỏa"],
    "parking": ["bãi xe", "bãi đỗ", "gửi xe", "giữ chỗ đỗ", "phiên gửi xe"],
    "public_transit": ["xe buýt", "metro", "tàu điện", "thẻ xe buýt", "tuyến buýt"],
    "maps": ["bản đồ", "chỉ đường", "tìm đường", "đường từ nhà", "lưu địa điểm"],
    "recipes": ["công thức", "cách nấu", "cách làm", "món ăn", "nấu ăn"],
    "translate": ["dịch sang tiếng", "dịch giúp", "dịch câu", "dịch qua tiếng"],
    "loyalty": ["điểm thưởng", "đổi điểm", "voucher", "mã giảm giá", "thành viên"],
}

SHORT_TYPE_MAP: Dict[str, str] = {
    "string": "str",
    "integer": "int",
    "number": "num",
    "boolean": "bool",
    "array": "list",
    "object": "obj",
}


class DynamicSchemaPruner(SchemaPruner):
    """Retains 100% of installed apps using ultra-compact 1-line tool signatures (~650-950 tokens total)."""

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        catalog_data: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(catalog_data=catalog_data)
        self.config = config or {}
        prune_cfg = self.config.get("schema_pruning", self.config)
        self.enable_dynamic_pruning = bool(prune_cfg.get("enable_dynamic_pruning", True))
        self.retain_meta_tools = bool(prune_cfg.get("retain_meta_tools", True))
        self.retain_xref_provider_read_tools = bool(
            prune_cfg.get("retain_xref_provider_read_tools", True)
        )
        self.compact_descriptions = bool(prune_cfg.get("compact_descriptions", True))
        # V3: Giữ 100% ứng dụng đã cài đặt để không bao giờ bị cắt mất tool cần gọi
        self.keep_all_installed_apps = bool(prune_cfg.get("keep_all_installed_apps", True))
        self.max_focused_apps = int(prune_cfg.get("max_focused_apps", 25))

        self.app_keywords: Dict[str, List[str]] = {
            k: list(v) for k, v in DOMAIN_KEYWORDS.items()
        }
        self._load_app_keywords()

    @staticmethod
    def canonical_app(app_name: str) -> str:
        a = str(app_name).strip()
        return APP_ALIASES.get(a, a)

    @staticmethod
    def to_compact_signature(spec: ToolSpec) -> str:
        """Serialize a ToolSpec into a single token-efficient line (~18-25 tokens).

        Example:
            banking.transfer(from_account_id*:str@banking.accounts, beneficiary_id*:str@banking.beneficiaries, amount*:int, note:str) [write] - Chuyển khoản
        """
        raw_params = spec.parameters if isinstance(spec.parameters, dict) else {}
        props = raw_params.get("properties") or {}
        req_set = set(spec.required_params or raw_params.get("required") or [])

        param_parts: List[str] = []
        for p_name, p_def in props.items():
            if not isinstance(p_def, dict):
                continue
            star = "*" if p_name in req_set else ""
            enums = p_def.get("enum")
            if isinstance(enums, list) and enums:
                enum_str = "|".join(str(x) for x in enums[:8])
                type_str = f"enum[{enum_str}]"
            else:
                raw_t = str(p_def.get("type") or "any").lower()
                type_str = SHORT_TYPE_MAP.get(raw_t, raw_t)
                if raw_t == "array" and isinstance(p_def.get("items"), dict):
                    item_t = str(p_def["items"].get("type") or "any").lower()
                    type_str = f"list[{SHORT_TYPE_MAP.get(item_t, item_t)}]"

            xref = spec.xref_params.get(p_name) or p_def.get("x-ref")
            xref_str = f"@{xref}" if xref else ""
            param_parts.append(f"{p_name}{star}:{type_str}{xref_str}")

        one_of_suffix = ""
        if spec.one_of_groups:
            groups_str = ",".join("|".join(g) for g in spec.one_of_groups if g)
            if groups_str:
                one_of_suffix = f" oneOf[{groups_str}]"

        desc = re.sub(r"\s+", " ", str(spec.description or "")).strip()[:65]
        return f"{spec.name}({', '.join(param_parts)}){one_of_suffix} [{spec.kind}] - {desc}"

    def _load_app_keywords(self) -> None:
        asr_cfg = self.config.get("asr", {})
        lex_path = Path(asr_cfg.get("lexicon_path", "configs/lexicon/code_switching_vi_en.yaml"))
        if lex_path.exists():
            with open(lex_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            raw_kw = data.get("app_keywords") or {}
            for app_name, kw_list in raw_kw.items():
                canon = self.canonical_app(app_name)
                if isinstance(kw_list, list):
                    bucket = self.app_keywords.setdefault(canon, [])
                    for k in kw_list:
                        kl = str(k).lower()
                        if kl not in bucket:
                            bucket.append(kl)

    def _extract_context_installed_tools(
        self, sample_context: Dict[str, Any]
    ) -> Dict[str, List[ToolSpec]]:
        installed = sample_context.get("installed_apps") or {}
        extracted: Dict[str, List[ToolSpec]] = {}

        if isinstance(installed, dict):
            for app_name, app_val in installed.items():
                app_id = str(app_name)
                extracted.setdefault(app_id, [])
                if isinstance(app_val, dict) and isinstance(app_val.get("tools"), list):
                    for t_item in app_val["tools"]:
                        if isinstance(t_item, dict):
                            spec = self.parse_tool_dict(t_item, default_app=app_id)
                            self.tools_by_name[spec.name] = spec
                            extracted[app_id].append(spec)
                        elif isinstance(t_item, str) and t_item in self.tools_by_name:
                            extracted[app_id].append(self.tools_by_name[t_item])
                if not extracted[app_id] and app_id in self.tools_by_app:
                    extracted[app_id] = list(self.tools_by_app[app_id])
        elif isinstance(installed, list):
            for item in installed:
                app_id = str(item)
                extracted[app_id] = list(self.tools_by_app.get(app_id, []))

        return extracted

    def score_installed_apps(
        self,
        installed_map: Dict[str, List[ToolSpec]],
        normalized_utterance: str,
        extracted_clues: Dict[str, Any],
    ) -> List[tuple]:
        lower = normalized_utterance.lower()
        utt_tokens = set(re.findall(r"\w+", lower))
        scored: List[tuple] = []

        for app_id, specs in installed_map.items():
            if app_id == "sys":
                continue
            sc = 0.0
            for kw in self.app_keywords.get(app_id, []):
                if kw in lower:
                    sc += 4.5
            for spec in specs:
                tool_short = spec.name.split(".")[-1].replace("_", " ").lower()
                if tool_short and len(tool_short) > 3 and tool_short in lower:
                    sc += 3.0
                desc_tokens = {w for w in re.findall(r"\w+", spec.description.lower()) if len(w) > 2}
                sc += 0.35 * len(utt_tokens & desc_tokens)

            if app_id == "smart_home" and any(k in extracted_clues for k in ("temperature", "device_types", "room")):
                sc += 4.5
            if app_id == "ride_hailing" and "destination_address" in extracted_clues and any(w in lower for w in ("đặt xe", "gọi xe", "đón")):
                sc += 4.5
            scored.append((sc, app_id))

        scored.sort(key=lambda x: (-x[0], x[1]))
        return scored

    def detect_intent_apps(
        self, normalized_utterance: str, extracted_clues: Dict[str, Any]
    ) -> List[str]:
        lower = normalized_utterance.lower()
        matched_apps: List[str] = []

        for app_id, kw_list in self.app_keywords.items():
            for kw in kw_list:
                if kw in lower:
                    canon = self.canonical_app(app_id)
                    if canon not in matched_apps:
                        matched_apps.append(canon)
                    break

        for app_id, specs in self.tools_by_app.items():
            canon = self.canonical_app(app_id)
            if canon == "sys" or canon in matched_apps:
                continue
            for spec in specs:
                tool_short = spec.name.split(".")[-1].replace("_", " ").lower()
                if tool_short and len(tool_short) > 3 and tool_short in lower:
                    matched_apps.append(canon)
                    break

        if any(k in extracted_clues for k in ("temperature", "device_types", "room")):
            if "smart_home" not in matched_apps:
                matched_apps.append("smart_home")
        if "destination_address" in extracted_clues and any(w in lower for w in ("đặt xe", "gọi xe", "đón tôi")):
            if "ride_hailing" not in matched_apps:
                matched_apps.append("ride_hailing")

        return matched_apps

    def prune_for_sample(
        self,
        sample_context: Dict[str, Any],
        normalized_utterance: str,
        extracted_clues: Optional[Dict[str, Any]] = None,
        forced_apps: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        clues = extracted_clues or {}
        installed_map = self._extract_context_installed_tools(sample_context)
        installed_app_names = list(installed_map.keys())
        installed_set: Set[str] = set(installed_app_names)

        intent_apps = self.detect_intent_apps(normalized_utterance, clues)
        candidate_apps = [app for app in intent_apps if app in installed_set]

        is_out_of_scope_likely = len(installed_app_names) == 0
        total_catalog_count = max(1, len(self.tools_by_name))

        # Sắp xếp app theo mức độ liên quan (history -> keyword -> điểm lexical), nhưng GIỮ 100% installed_apps
        scored_installed = self.score_installed_apps(installed_map, normalized_utterance, clues)
        ordered_apps: List[str] = []
        for fa in (forced_apps or []):
            canon_fa = self.canonical_app(fa)
            if canon_fa in installed_set and canon_fa not in ordered_apps:
                ordered_apps.append(canon_fa)
        for ca in candidate_apps:
            if ca not in ordered_apps:
                ordered_apps.append(ca)
        for _, app_id in scored_installed:
            if app_id not in ordered_apps:
                ordered_apps.append(app_id)
        for app_id in installed_app_names:
            if app_id not in ordered_apps:
                ordered_apps.append(app_id)

        if self.keep_all_installed_apps:
            focused_apps = ordered_apps
        else:
            focused_apps = ordered_apps[: self.max_focused_apps]

        selected_tools: List[ToolSpec] = []
        seen_names: Set[str] = set()

        for app_id in focused_apps:
            for spec in installed_map.get(app_id, []):
                if spec.name not in seen_names:
                    selected_tools.append(spec)
                    seen_names.add(spec.name)

        if self.retain_xref_provider_read_tools:
            referenced_apps: Set[str] = set()
            for spec in list(selected_tools):
                for xref_target in spec.xref_params.values():
                    ref_app = xref_target.split(".")[0]
                    if ref_app in installed_set:
                        referenced_apps.add(ref_app)
            for ref_app in referenced_apps:
                for spec in installed_map.get(ref_app, []):
                    if spec.is_read and spec.name not in seen_names:
                        selected_tools.append(spec)
                        seen_names.add(spec.name)

        if self.retain_meta_tools:
            meta_spec = self.tools_by_name.get("sys.ask_missing_info", self.META_ASK_MISSING_SPEC)
            if meta_spec.name not in seen_names:
                selected_tools.append(meta_spec)
                seen_names.add(meta_spec.name)

        tool_signatures = [self.to_compact_signature(t) for t in selected_tools]
        reduction = 1.0 - (len(selected_tools) / float(total_catalog_count))

        return {
            "tools": selected_tools,
            "candidate_apps": candidate_apps if candidate_apps else focused_apps,
            "focused_apps": focused_apps,
            "is_out_of_scope_likely": is_out_of_scope_likely,
            "tool_signatures": tool_signatures,
            "schemas_json": [
                self.to_compact_json(t, self.compact_descriptions) for t in selected_tools
            ],
            "stats": {
                "total_catalog_tools": total_catalog_count,
                "pruned_tools_count": len(selected_tools),
                "reduction_ratio": round(max(0.0, reduction), 4),
            },
        }
