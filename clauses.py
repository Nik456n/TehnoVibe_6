"""Ссылки на пункты документа в тексте условий («п. 4.1», «см. п. 4.1 правил»)."""
from __future__ import annotations

import re

_CLAUSE_REFERENCE = re.compile(
    r"^\s*(?:(?:см\.|согласно|в соответствии с)\s*)?(?:п\.?|пп\.?|пункт\w*)\s*(\d+(?:\.\d+)*)(?:\s+правил\w*)?\s*[.;,]?\s*$",
    re.IGNORECASE,
)


def clause_reference(text: str | None) -> str | None:
    """Номер пункта, если «условие» состоит только из ссылки на пункт («п. 4.1»), иначе None.

    В листе полиса риски перечислены таблицей со ссылкой на пункт правил. Это указатель, а не условие.
    """
    match = _CLAUSE_REFERENCE.match(text or "")
    return match.group(1) if match else None
