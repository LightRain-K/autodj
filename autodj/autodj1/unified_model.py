"""AUTODJ-1 unified: ОДНА мультимодальная модель вместо связки
«MERT + CLAP + bge + эвристики + отдельный ranker».

Архитектура (один backbone, один чекпоинт, один inference):
- аудио трека: окна музыкального энкодера (сейчас MERT 3x768 как инициализация
  аудио-башни; проектор обучается внутри модели) -> audio-токены;
- текст трека (название, смысл, темы, lyrics) и команда DJ на русском:
  токенизируются тем же токенизатором, что у backbone, и идут текстовыми
  токенами в общий трансформер (bge-m3 из решения убран);
- метаданные (BPM/энергия/роль) и датчики зала (микрофон/апплодисменты/
  оценки DJ/QR/движение) -> по одному токену-проекции;
- backbone: "qwen" — Qwen3-4B (4-bit, заморожен; обучаются проектор,
  головы и опционально LoRA) или "tiny" — маленький трансформер того же
  интерфейса для smoke-проверок и лёгкого окружения;
- головы: выбор следующего трека (score по SEP-позиции кандидата),
  оценка перехода A->B, реакция/контекст (прогноз по anchor+датчикам).

DSP-микшер, DMX и валидатор команд остаются исполнительным слоем снаружи:
модель принимает решение, исполнитель применяет его.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

from ..torch_env import ensure_torch

torch = ensure_torch()
nn = torch.nn
F = torch.nn.functional

from .features import META_DIM

ARCH_NAME = "autodj1_unified_v1"

# Фиксированный вектор событий зала/интерфейса (0 = нет данных, имеется
# флаг наличия в последнем индексе). Порядок документирован здесь, его
# нельзя менять без bump версии архива данных.
SENSOR_NAMES = (
    "mic_rms",        # 0 уровень микрофона зала 0..1
    "applause",       # 1 аплодисменты/крики 0..1
    "dance_proxy",    # 2 прокси танцпола (движение/QR/камера) 0..1
    "crowd_energy",   # 3 общая энергия зала 0..1
    "dj_rating",      # 4 оценка DJ текущего трека -1..1
    "skip_recent",    # 5 доля недавних пропусков 0..1
    "time_of_night",  # 6 прогресс вечера 0..1
    "hour_sin",       # 7 время суток sin
    "hour_cos",       # 8 время суток cos
    "event_role",     # 9 роль/фаза события (preparty..postparty)/5
    "bpm_drift",      # 10 отклонение темпа зала от трека
    "volume",         # 11 громкость мастера 0..1
    "reserved0", "reserved1", "reserved2",
    "has_sensors",    # 15 есть ли хоть какие-то датчики зала
)
SENSOR_DIM = len(SENSOR_NAMES)

# Типы токенов в общей последовательности.
TOK_COMMAND, TOK_SENSOR, TOK_AUDIO, TOK_TEXT, TOK_META, TOK_SEP = range(6)
N_TOKEN_TYPES = 6


class UnifiedAutodj1(nn.Module):
    def __init__(self, backbone: str = "tiny", qwen_path: str = "",
                 use_lora: bool = False, vocab_size: int = 8192,
                 mert_dim: int = 768, meta_dim: int = META_DIM,
                 sensor_dim: int = SENSOR_DIM, d_model: int = 256,
                 n_heads: int = 4, n_layers: int = 2,
                 dropout: float = 0.1, gradient_checkpointing: bool = True,
                 pool: str = "sep", pool_norm: bool = False):
        super().__init__()
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.pool = str(pool or "sep").lower()
        self.pool_norm_enabled = bool(pool_norm)
        self.backbone_kind = str(backbone or "tiny").lower()
        self.mert_dim = int(mert_dim)
        self.meta_dim = int(meta_dim)
        self.sensor_dim = int(sensor_dim)
        self.vocab_size = int(vocab_size)
        self.use_lora = bool(use_lora)
        self.qwen_path = str(qwen_path or "")
        self.backbone = None
        self.text_embedding = None

        if self.backbone_kind == "qwen":
            d = self._build_qwen_backbone()
        elif self.backbone_kind == "tiny":
            d = int(d_model)
            self.text_embedding = nn.Embedding(
                int(vocab_size), d, padding_idx=0)
            layer = nn.TransformerEncoderLayer(
                d_model=d, nhead=int(n_heads), dim_feedforward=d * 2,
                dropout=float(dropout), activation="gelu",
                batch_first=True, norm_first=True)
            self.tiny_encoder = nn.TransformerEncoder(
                layer, num_layers=int(n_layers))
            self.tiny_final_norm = nn.LayerNorm(d)
        else:
            raise ValueError(
                f"backbone: ожидается 'tiny' или 'qwen', получено "
                f"{self.backbone_kind!r}")

        self.d_model = int(d)
        self.config = {
            "backbone": self.backbone_kind,
            "qwen_path": self.qwen_path,
            "use_lora": bool(self.use_lora),
            "vocab_size": int(vocab_size),
            "mert_dim": int(mert_dim),
            "meta_dim": int(meta_dim),
            "sensor_dim": int(sensor_dim),
            "d_model": int(d),
            "n_heads": int(n_heads),
            "n_layers": int(n_layers),
            "dropout": float(dropout),
            "gradient_checkpointing": bool(self.gradient_checkpointing),
            "pool": self.pool,
            "pool_norm": bool(self.pool_norm_enabled),
        }

        # Проекции в общее пространство backbone.
        self.audio_proj = nn.Sequential(
            nn.Linear(int(mert_dim), d), nn.GELU(),
            nn.Linear(d, d))
        self.audio_norm = nn.LayerNorm(d)
        self.meta_proj = nn.Sequential(
            nn.Linear(int(meta_dim), d), nn.GELU(), nn.Linear(d, d))
        self.sensor_proj = nn.Sequential(
            nn.Linear(int(sensor_dim), d), nn.GELU(), nn.Linear(d, d))
        self.type_emb = nn.Parameter(torch.zeros(1, N_TOKEN_TYPES, d))
        nn.init.normal_(self.type_emb, std=0.02)
        self.sep_token = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.normal_(self.sep_token, std=0.02)
        self.out_norm = nn.LayerNorm(d)
        # LayerNorm на пуленых признаках: скрытые состояния backbone сильно
        # анизотропны (косинус ~0,75 между разными треками); без нормализации
        # голова видит почти константный вектор и end-to-end обучение rank
        # не идёт (зонд на стандартизованных признаках при этом учится сразу).
        self.pool_norm = nn.LayerNorm(d)

        def _head(in_dim: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(in_dim, d), nn.GELU(),
                nn.Dropout(float(dropout)),
                nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))

        self.rank_head = _head(d)
        self.rank_head_iso = _head(d * 4)
        self.transition_head = _head(d * 2)
        self.reaction_head = _head(d * 2)
        # Обучаемые проекции alignment (как в v0): без них mean/SEP-pool
        # замороженного backbone схлопывается в общую компоненту.
        self.align_audio = nn.Sequential(
            nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.align_text = nn.Sequential(
            nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))

    # ---------------------------------------------------------- backbone
    def _build_qwen_backbone(self) -> int:
        path = self.qwen_path
        if not path:
            try:
                from ..local_llm import base_dir
                bd = base_dir()
                path = str(bd) if bd else ""
            except Exception:  # noqa: BLE001
                path = ""
        if not path or not (Path(path) / "config.json").exists():
            raise FileNotFoundError(
                "Qwen3-4B не найден: укажи --qwen-path или положи модель в "
                "D:/AutoDJModels/Qwen3-4B-Instruct-2507-HF")
        self.qwen_path = str(path)
        from transformers import (AutoModelForCausalLM,
                                  BitsAndBytesConfig)

        dev_cuda = bool(torch.cuda.is_available())
        if dev_cuda:
            qc = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16)
            model = AutoModelForCausalLM.from_pretrained(
                path, quantization_config=qc, device_map="auto",
                torch_dtype=torch.float16, local_files_only=True)
        else:
            model = AutoModelForCausalLM.from_pretrained(
                path, device_map="cpu", torch_dtype=torch.float32,
                local_files_only=True)
        for p in model.parameters():
            p.requires_grad_(False)
        if self.gradient_checkpointing and not self.use_lora:
            try:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False})
            except Exception:  # noqa: BLE001
                pass
        self.backbone = model
        if self.use_lora:
            from peft import LoraConfig, get_peft_model

            cfg = LoraConfig(
                r=16, lora_alpha=32, lora_dropout=0.05,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                task_type="CAUSAL_LM")
            self.backbone = get_peft_model(model, cfg)
            try:
                self.backbone.enable_input_require_grads()
            except Exception:  # noqa: BLE001
                pass
            if self.gradient_checkpointing:
                try:
                    self.backbone.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False})
                except Exception:  # noqa: BLE001
                    pass
        hidden = int(model.config.hidden_size)
        return hidden

    def _qwen_core(self):
        m = self.backbone
        # PeftModelForCausalLM -> base_model.model (Qwen3ForCausalLM) -> .model
        for attr in ("base_model",):
            inner = getattr(m, attr, None)
            if inner is not None and hasattr(inner, "model"):
                m = inner.model
                break
        return m.model  # Qwen3Model

    def _embed_text(self, ids: torch.Tensor) -> torch.Tensor:
        if self.backbone_kind == "qwen":
            emb = self.backbone.get_input_embeddings()
            return emb(ids)
        return self.text_embedding(ids)

    def _run_backbone(self, embeds: torch.Tensor,
                      mask: torch.Tensor) -> torch.Tensor:
        if self.backbone_kind == "qwen":
            core = self._qwen_core()
            out = core(inputs_embeds=embeds,
                       attention_mask=mask.long())
            return self.out_norm(out.last_hidden_state)
        out = self.tiny_encoder(embeds, src_key_padding_mask=~mask)
        return self.tiny_final_norm(out)

    # ---------------------------------------------------------- tokens
    def _track_tokens(self, mert: torch.Tensor, text_ids: torch.Tensor,
                      text_mask: torch.Tensor,
                      meta: torch.Tensor) -> torch.Tensor:
        """mert [.., W, Dm], text_ids [.., L], meta [.., meta_dim]
        -> [.., W+L+1, d] (audio-окна + текст + meta-токен)."""
        audio_tok = self.audio_norm(self.audio_proj(mert))
        audio_tok = audio_tok + self.type_emb[:, [TOK_AUDIO]]
        text_tok = self._embed_text(text_ids)
        text_tok = text_tok + self.type_emb[:, [TOK_TEXT]]
        text_tok = text_tok * text_mask.unsqueeze(-1).to(text_tok.dtype)
        meta_tok = self.meta_proj(meta).unsqueeze(-2)
        meta_tok = meta_tok + self.type_emb[:, [TOK_META]]
        return torch.cat([audio_tok, text_tok, meta_tok], dim=-2)

    def _forward_isolated(self, batch: dict) -> dict:
        """Каждый трек кодируется ОТДЕЛЬНО короткой последовательностью
        [audio | text | meta] тем же backbone; представление трека =
        mean-pool по текстовым позициям (аудио влияет через внимание).
        Именно в таком виде замороженные признаки оказались обучаемыми
        у зонда (val 0,484), тогда как контекстный вариант не учился."""
        a_mert = batch["a_mert"]
        c_mert = batch["c_mert"]
        b, w = a_mert.shape[0], a_mert.shape[1]
        n = c_mert.shape[1]
        dev = a_mert.device
        d = self.d_model
        text_len = batch["a_text_ids"].shape[1]

        def _track_mask(text_mask):
            audio_m = torch.ones(
                (text_mask.shape[0], w), dtype=torch.bool, device=dev)
            meta_m = torch.ones(
                (text_mask.shape[0], 1), dtype=torch.bool, device=dev)
            return torch.cat([audio_m, text_mask.bool(), meta_m], dim=1)

        anchor_tok = self._track_tokens(
            a_mert, batch["a_text_ids"], batch["a_text_mask"],
            batch["a_meta"])
        cand_tok = self._track_tokens(
            c_mert.reshape(b * n, w, self.mert_dim),
            batch["c_text_ids"].reshape(b * n, -1),
            batch["c_text_mask"].reshape(b * n, -1),
            batch["c_meta"].reshape(b * n, self.meta_dim))

        cmd_ids = batch.get("command_ids")
        if cmd_ids is None:
            cmd_ids = torch.zeros((b, 0), dtype=torch.long, device=dev)
            cmd_mask = torch.zeros((b, 0), dtype=torch.bool, device=dev)
        else:
            cmd_mask = batch.get(
                "command_mask", torch.ones_like(cmd_ids, dtype=torch.bool))
        lc = cmd_ids.shape[1]
        cmd_tok = self._embed_text(cmd_ids) if lc else \
            torch.zeros((b, 0, d), device=dev, dtype=anchor_tok.dtype)
        if lc:
            cmd_tok = cmd_tok + self.type_emb[:, [TOK_COMMAND]]
            cmd_tok = cmd_tok * cmd_mask.unsqueeze(-1).to(cmd_tok.dtype)

        sensors = batch.get("sensors")
        if sensors is None:
            sensors = torch.zeros((b, self.sensor_dim), device=dev,
                                  dtype=anchor_tok.dtype)
        sensor_tok = self.sensor_proj(sensors).unsqueeze(1)
        sensor_tok = sensor_tok + self.type_emb[:, [TOK_SENSOR]]

        anchor_seq = torch.cat([cmd_tok, sensor_tok, anchor_tok], dim=1)
        anchor_mask = torch.cat([
            cmd_mask.bool(),
            torch.ones((b, 1), dtype=torch.bool, device=dev),
            _track_mask(batch["a_text_mask"])], dim=1)
        cand_mask_all = _track_mask(batch["c_text_mask"].reshape(b * n, -1))

        a_hidden = self._run_backbone(anchor_seq, anchor_mask)
        c_hidden = self._run_backbone(cand_tok, cand_mask_all)

        def _text_mean(hidden, offset, text_mask):
            seg = hidden[:, offset + w:offset + w + text_len]
            wgt = text_mask.bool().unsqueeze(-1).to(seg.dtype)
            return (seg * wgt).sum(dim=1) / wgt.sum(dim=1).clamp(min=1.0)

        anchor_p = _text_mean(a_hidden, lc + 1, batch["a_text_mask"])
        cand_p = _text_mean(c_hidden, 0,
                            batch["c_text_mask"].reshape(b * n, -1))
        cand_p = cand_p.reshape(b, n, d)
        if self.pool_norm_enabled:
            anchor_p = self.pool_norm(anchor_p)
            cand_p = self.pool_norm(cand_p)

        anchor_e = anchor_p.unsqueeze(1).expand(b, n, d)
        pair_feat = torch.cat(
            [anchor_e, cand_p, anchor_e * cand_p,
             (anchor_e - cand_p).abs()], dim=-1)
        rank_logits = self.rank_head_iso(pair_feat).squeeze(-1)
        trans_feat = torch.cat([anchor_e, cand_p], dim=-1)
        transition_logits = self.transition_head(trans_feat).squeeze(-1)
        reaction = self.reaction_head(
            torch.cat([anchor_p, sensor_tok.squeeze(1)], dim=-1))

        cand_mask = batch.get("mask")
        if cand_mask is not None:
            rank_logits = rank_logits.masked_fill(~cand_mask, -1e9)
            transition_logits = transition_logits.masked_fill(
                ~cand_mask, -1e9)
        return {"rank_logits": rank_logits,
                "transition_logits": transition_logits,
                "reaction": reaction}

    def forward(self, batch: dict) -> dict:
        if self.pool == "isolated":
            return self._forward_isolated(batch)
        a_mert = batch["a_mert"]            # [B, W, Dm]
        c_mert = batch["c_mert"]            # [B, N, W, Dm]
        b, w = a_mert.shape[0], a_mert.shape[1]
        n = c_mert.shape[1]
        dev = a_mert.device
        d = self.d_model

        anchor_tok = self._track_tokens(
            a_mert, batch["a_text_ids"], batch["a_text_mask"],
            batch["a_meta"])                # [B, Ta, d]
        ta = anchor_tok.shape[1]

        c_flat = self._track_tokens(
            c_mert.reshape(b * n, w, self.mert_dim),
            batch["c_text_ids"].reshape(b * n, -1),
            batch["c_text_mask"].reshape(b * n, -1),
            batch["c_meta"].reshape(b * n, self.meta_dim))
        cand_tok = c_flat.reshape(b, n, c_flat.shape[1], d)
        tc = cand_tok.shape[2]

        cmd_ids = batch.get("command_ids")
        if cmd_ids is None:
            cmd_ids = torch.zeros((b, 0), dtype=torch.long, device=dev)
            cmd_mask = torch.zeros((b, 0), dtype=torch.bool, device=dev)
        else:
            cmd_mask = batch.get(
                "command_mask",
                torch.ones_like(cmd_ids, dtype=torch.bool))
        lc = cmd_ids.shape[1]
        cmd_tok = self._embed_text(cmd_ids) if lc else \
            torch.zeros((b, 0, d), device=dev, dtype=anchor_tok.dtype)
        if lc:
            cmd_tok = cmd_tok + self.type_emb[:, [TOK_COMMAND]]
            cmd_tok = cmd_tok * cmd_mask.unsqueeze(-1).to(cmd_tok.dtype)

        sensors = batch.get("sensors")
        if sensors is None:
            sensors = torch.zeros((b, self.sensor_dim), device=dev,
                                  dtype=anchor_tok.dtype)
        sensor_tok = self.sensor_proj(sensors).unsqueeze(1)
        sensor_tok = sensor_tok + self.type_emb[:, [TOK_SENSOR]]

        sep = self.sep_token.expand(b, 1, d)
        sep_tok = sep + self.type_emb[:, [TOK_SEP]]

        prefix_len = lc + 1 + ta + 1
        cand_block = tc + 1
        total = prefix_len + n * cand_block
        embeds = torch.zeros((b, total, d), device=dev,
                             dtype=anchor_tok.dtype)
        mask = torch.zeros((b, total), dtype=torch.bool, device=dev)

        def _put(start, x):
            embeds[:, start:start + x.shape[1]] = x
            mask[:, start:start + x.shape[1]] = True

        pos = 0
        if lc:
            _put(pos, cmd_tok)
            # маски внутри команды сохраняем как есть
            mask[:, pos:pos + lc] = cmd_mask.to(dev)
            pos += lc
        _put(pos, sensor_tok); pos += 1
        _put(pos, anchor_tok); pos += ta
        anchor_sep_pos = pos
        _put(pos, sep_tok); pos += 1
        cand_sep_positions = []
        cand_spans = []
        for i in range(n):
            cand_spans.append((pos, tc))
            _put(pos, cand_tok[:, i])
            pos += tc
            cand_sep_positions.append(pos)
            _put(pos, sep_tok); pos += 1

        hidden = self._run_backbone(embeds, mask)  # [B, T, d]
        if self.pool == "mean":
            def _masked_mean(start, length):
                seg = hidden[:, start:start + length]
                w = mask[:, start:start + length].unsqueeze(-1).to(seg.dtype)
                return (seg * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)

            anchor_start = (lc + 1) if lc else 1
            anchor_h = _masked_mean(anchor_start, ta)
            cand_h = torch.stack(
                [_masked_mean(s, ln) for s, ln in cand_spans], dim=1)
            if self.pool_norm_enabled:
                anchor_h = self.pool_norm(anchor_h)
                cand_h = self.pool_norm(cand_h)
        else:
            anchor_h = hidden[:, anchor_sep_pos]
            cand_h = torch.stack(
                [hidden[:, p] for p in cand_sep_positions], dim=1)  # [B, N, d]
            if self.pool_norm_enabled:
                anchor_h = self.pool_norm(anchor_h)
                cand_h = self.pool_norm(cand_h)
        rank_logits = self.rank_head(cand_h).squeeze(-1)
        trans_feat = torch.cat(
            [anchor_h.unsqueeze(1).expand(b, n, d), cand_h], dim=-1)
        transition_logits = self.transition_head(trans_feat).squeeze(-1)
        sensor_h = hidden[:, (lc if lc else 0)]
        reaction_feat = torch.cat([anchor_h, sensor_h], dim=-1)
        reaction = self.reaction_head(reaction_feat)  # [B, 1]

        cand_mask = batch.get("mask")
        if cand_mask is not None:
            rank_logits = rank_logits.masked_fill(~cand_mask, -1e9)
            transition_logits = transition_logits.masked_fill(
                ~cand_mask, -1e9)
        return {"rank_logits": rank_logits,
                "transition_logits": transition_logits,
                "reaction": reaction}

    # ------------------------------------------------- alignment аудио<->текст
    def pooled_track_embedding(self, mert: torch.Tensor | None = None,
                               text_ids: torch.Tensor | None = None,
                               text_mask: torch.Tensor | None = None
                               ) -> torch.Tensor:
        """Пул-объём трека по ОДНОЙ модальности в том же backbone:
        только аудио-окна или только текстовые токены, mean-pool по
        содержательным позициям (SEP-pool схлопывается в константу на
        старте обучения — градиент alignment исчезает).
        Метаданные сюда не подаются — иначе alignment тривиально сойдётся
        по одинаковому meta на обеих сторонах."""
        if mert is not None:
            toks = self.audio_norm(self.audio_proj(mert))
            toks = toks + self.type_emb[:, [TOK_AUDIO]]
            mask = torch.ones(toks.shape[:2], dtype=torch.bool,
                              device=toks.device)
        elif text_ids is not None:
            toks = self._embed_text(text_ids)
            toks = toks + self.type_emb[:, [TOK_TEXT]]
            if text_mask is not None:
                mask = text_mask.bool()
                toks = toks * mask.unsqueeze(-1).to(toks.dtype)
            else:
                mask = torch.ones(toks.shape[:2], dtype=torch.bool,
                                  device=toks.device)
        else:
            raise ValueError("нужны mert или text_ids")
        hidden = self._run_backbone(toks, mask)
        w = mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)
        if self.pool_norm_enabled:
            pooled = self.pool_norm(pooled)
        return pooled

    def alignment_embeddings(self, mert: torch.Tensor,
                             text_ids: torch.Tensor,
                             text_mask: torch.Tensor):
        """L2-нормированные аудио- и текст-эмбеддинги одного трека в общем
        пространстве backbone (для InfoNCE в обе стороны)."""
        pa = self.pooled_track_embedding(mert=mert)
        pt = self.pooled_track_embedding(text_ids=text_ids,
                                         text_mask=text_mask)
        # Центрирование по батчу: общая компонента скрытых состояний
        # (косинус ~0,75 между разными треками) иначе даёт вырожденный
        # минимум InfoNCE «все эмбеддинги одинаковые» с нулевым градиентом.
        if pa.shape[0] > 1:
            pa = pa - pa.mean(dim=0, keepdim=True)
            pt = pt - pt.mean(dim=0, keepdim=True)
        za = F.normalize(self.align_audio(pa), dim=-1)
        zt = F.normalize(self.align_text(pt), dim=-1)
        return za, zt

    # ---------------------------------------------------------- сведения
    def param_counts(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters()
                        if p.requires_grad)
        return {"total": int(total), "trainable": int(trainable)}

    def trainable_state_dict(self) -> dict:
        names = {n for n, p in self.named_parameters() if p.requires_grad}
        sd = self.state_dict()
        return {k: v for k, v in sd.items()
                if k in names or k.split(".")[0] in
                ("audio_proj", "audio_norm", "meta_proj", "sensor_proj",
                 "type_emb", "sep_token", "rank_head", "rank_head_iso",
                 "transition_head",
                 "reaction_head", "align_audio", "align_text", "out_norm",
                 "pool_norm", "text_embedding", "tiny_encoder",
                 "tiny_final_norm")}


def save_unified_checkpoint(path: str | Path, model: UnifiedAutodj1,
                            extra: dict | None = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arch": ARCH_NAME,
        "config": dict(model.config),
        "state_dict": model.trainable_state_dict(),
        "extra": dict(extra or {}),
    }
    fd, tmp = tempfile.mkstemp(prefix=p.name + ".", suffix=".tmp",
                               dir=str(p.parent))
    os.close(fd)
    try:
        torch.save(payload, tmp)
        os.replace(tmp, str(p))
    finally:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass


def load_unified_checkpoint(path: str | Path, map_location="cpu"):
    payload = torch.load(str(path), map_location=map_location,
                         weights_only=False)
    cfg = dict(payload.get("config") or {})
    model = UnifiedAutodj1(**cfg)
    missing, unexpected = model.load_state_dict(
        payload.get("state_dict") or {}, strict=False)
    model.eval()
    extra = dict(payload.get("extra") or {})
    extra["_load_missing"] = [str(x) for x in missing]
    extra["_load_unexpected"] = [str(x) for x in unexpected]
    return model, extra
