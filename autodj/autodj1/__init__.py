"""AUTODJ-1: единая музыкальная модель.

- v0 (``Autodj1PairRanker``): историческое ядро на замороженных
  MERT+CLAP+bge — оставлено как baseline/active-подбор в окне вкуса.
- unified (``UnifiedAutodj1``): ОДНА мультимодальная модель — аудио-окна,
  текст токенами backbone (Qwen3-4B, опционально LoRA), метаданные и
  датчики зала в общем трансформере; головы выбора трека, перехода и
  реакции. См. unified_model.py и AUTODJ1_PLAN.md.
"""
from .features import AudioFeatureBank, META_DIM, ROLE_VOCAB, track_meta_vector  # noqa: F401
from .dataset import TasteListwiseDataset, collate_listwise  # noqa: F401
from .model import Autodj1PairRanker, load_checkpoint, save_checkpoint  # noqa: F401
from .unified_model import (  # noqa: F401
    SENSOR_DIM, SENSOR_NAMES, UnifiedAutodj1, load_unified_checkpoint,
    save_unified_checkpoint)
from .unified_data import (  # noqa: F401
    RaveformUnifiedDataset, UnifiedTasteDataset, collate_unified,
    load_raveform_mert, text_to_ids, track_text)
