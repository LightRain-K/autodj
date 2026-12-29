"""AUTODJ-1 v0: listwise-ранжирование кандидатов после якоря A.

Один обучаемый модуль (позже — голова ранжирования единой модели):
- кодирует MERT-окна (3 x 768) + CLAP (512) + текст (bge-m3 1024:
  название + смысл + темы + текст песни) + метаданные (BPM/энергия/роль);
- cross-attention между якорем и каждым кандидатом;
- выдаёт score для каждого кандидата; обучение — CrossEntropy по выбору.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

from ..torch_env import ensure_torch

torch = ensure_torch()
nn = torch.nn

from .features import META_DIM  # noqa: E402

ARCH_NAME = "autodj1_pair_ranker_v0"


class Autodj1PairRanker(nn.Module):
    def __init__(self, mert_dim: int = 768, clap_dim: int = 512,
                 text_dim: int = 1024, meta_dim: int = META_DIM,
                 n_windows: int = 3, d_model: int = 192, n_heads: int = 4,
                 n_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.config = {
            "mert_dim": int(mert_dim), "clap_dim": int(clap_dim),
            "text_dim": int(text_dim), "meta_dim": int(meta_dim),
            "n_windows": int(n_windows),
            "d_model": int(d_model), "n_heads": int(n_heads),
            "n_layers": int(n_layers), "dropout": float(dropout),
        }
        d = int(d_model)
        n_win = int(n_windows)
        self.mert_proj = nn.Linear(int(mert_dim), d)
        self.clap_proj = nn.Linear(int(clap_dim), d)
        self.text_proj = nn.Linear(int(text_dim), d)
        # токены трека: CLAP (звук) + текст (название/смысл/текст песни) + MERT-окна
        self.type_emb = nn.Parameter(torch.zeros(1, 2 + n_win, d))
        nn.init.normal_(self.type_emb, mean=0.0, std=0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.normal_(self.cls, mean=0.0, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=int(n_heads), dim_feedforward=d * 2,
            dropout=float(dropout), activation="gelu", batch_first=True,
            norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=int(n_layers))
        self.norm = nn.LayerNorm(d)
        self.cross_a2c = nn.MultiheadAttention(
            d, int(n_heads), dropout=float(dropout), batch_first=True)
        self.cross_c2a = nn.MultiheadAttention(
            d, int(n_heads), dropout=float(dropout), batch_first=True)
        self.meta_proj = nn.Sequential(
            nn.Linear(int(meta_dim) * 4, d), nn.GELU(),
            nn.Linear(d, d))
        self.head = nn.Sequential(
            nn.Linear(d * 7, d), nn.GELU(), nn.Dropout(float(dropout)),
            nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        # Проекции для self-supervised alignment «звук ↔ текст»
        self.align_audio = nn.Sequential(
            nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.align_text = nn.Sequential(
            nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))

    def _encode(self, mert: torch.Tensor, clap: torch.Tensor,
                text: torch.Tensor) -> torch.Tensor:
        # mert: [B, W, mert_dim], clap: [B, clap_dim], text: [B, text_dim]
        b = mert.shape[0]
        clap_tok = self.clap_proj(clap).unsqueeze(1)
        text_tok = self.text_proj(text).unsqueeze(1)
        win_tok = self.mert_proj(mert)
        tok = torch.cat([clap_tok, text_tok, win_tok], dim=1) + self.type_emb
        cls = self.cls.expand(b, 1, -1)
        seq = torch.cat([cls, tok], dim=1)
        out = self.encoder(seq)
        return self.norm(out)

    def alignment_embeddings(self, a_mert: torch.Tensor, a_clap: torch.Tensor,
                             a_text: torch.Tensor) -> tuple[torch.Tensor,
                                                            torch.Tensor]:
        """Отдельные L2-нормированные эмбеддинги звука и текста в общем пространстве.

        Audio-ветка видит только MERT+CLAP, text-ветка — только текст; alignment-
        лосс (InfoNCE) сближает их для одного и того же трека.
        """
        zt = torch.zeros_like(a_text)
        ha = self._encode(a_mert, a_clap, zt)[:, 0]
        za = torch.nn.functional.normalize(self.align_audio(ha), dim=-1)
        zm = torch.zeros_like(a_mert)
        zc = torch.zeros_like(a_clap)
        ht = self._encode(zm, zc, a_text)[:, 0]
        ztx = torch.nn.functional.normalize(self.align_text(ht), dim=-1)
        return za, ztx

    def forward(self, a_mert: torch.Tensor, a_clap: torch.Tensor,
                a_text: torch.Tensor, a_meta: torch.Tensor,
                c_mert: torch.Tensor, c_clap: torch.Tensor,
                c_text: torch.Tensor, c_meta: torch.Tensor,
                mask: torch.Tensor | None = None) -> torch.Tensor:
        b, n = c_mert.shape[0], c_mert.shape[1]
        w, md = c_mert.shape[2], c_mert.shape[3]
        cd, td = c_clap.shape[-1], c_text.shape[-1]
        ra = self._encode(a_mert, a_clap, a_text)   # [B, S, d]
        pa = ra[:, 0]                               # [B, d]
        rc = self._encode(c_mert.reshape(b * n, w, md),
                          c_clap.reshape(b * n, cd),
                          c_text.reshape(b * n, td))
        rc = rc.reshape(b, n, rc.shape[1], rc.shape[2])
        pc = rc[:, :, 0, :]                         # [B, N, d]
        s = ra.shape[1]
        d = ra.shape[2]
        q_rep = ra.unsqueeze(1).expand(b, n, s, d).reshape(b * n, s, d)
        kv = rc.reshape(b * n, rc.shape[2], d)
        a2c, _ = self.cross_a2c(q_rep, kv, kv, need_weights=False)
        a2c = a2c[:, 0].reshape(b, n, d)
        c2a, _ = self.cross_c2a(pc.reshape(b * n, 1, d), q_rep, q_rep,
                                need_weights=False)
        c2a = c2a[:, 0].reshape(b, n, d)
        ma = a_meta.unsqueeze(1).expand(b, n, a_meta.shape[-1])
        pair_meta = torch.cat(
            [ma, c_meta, (ma - c_meta).abs(), ma * c_meta], dim=-1)
        mp = self.meta_proj(pair_meta)
        pa_e = pa.unsqueeze(1).expand(b, n, d)
        feat = torch.cat(
            [pa_e, pc, pa_e * pc, (pa_e - pc).abs(), a2c, c2a, mp], dim=-1)
        logits = self.head(feat).squeeze(-1)
        if mask is not None:
            logits = logits.masked_fill(~mask, -1e9)
        return logits


def save_checkpoint(path: str | Path, model: Autodj1PairRanker,
                    extra: dict | None = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arch": ARCH_NAME,
        "config": dict(getattr(model, "config", {}) or {}),
        "state_dict": model.state_dict(),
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


def load_checkpoint(path: str | Path,
                    map_location="cpu") -> tuple[Autodj1PairRanker, dict]:
    payload = torch.load(str(path), map_location=map_location,
                         weights_only=False)
    cfg = dict(payload.get("config") or {})
    model = Autodj1PairRanker(**cfg)
    model.load_state_dict(payload.get("state_dict") or {})
    model.eval()
    return model, dict(payload.get("extra") or {})
