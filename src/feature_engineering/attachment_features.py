"""Attachment metadata and risk feature extraction."""

from __future__ import annotations

import re
from typing import Any

RISKY_EXTENSIONS = {
    "exe",
    "scr",
    "bat",
    "cmd",
    "com",
    "pif",
    "js",
    "jse",
    "vbs",
    "vbe",
    "wsf",
    "ps1",
    "hta",
    "jar",
    "msi",
    "dll",
    "iso",
    "img",
    "zip",
    "rar",
    "7z",
    "xlsm",
    "docm",
    "pptm",
    "html",
    "htm",
    "svg",
}

ATTACHED_FILE_RE = re.compile(
    r"(?:see\s+attached\s+file\s*:\s*|attachment\s*:\s*|filename\s*=\s*\"?)([a-z0-9_.\s-]{2,80}\.[a-z0-9]{2,6})",
    re.IGNORECASE,
)
FILENAME_EXT_RE = re.compile(
    r"\b([a-z0-9_-]+(?:\s*\.\s*[a-z0-9]{2,5}){1,2})\b",
    re.IGNORECASE,
)
DOUBLE_EXT_RE = re.compile(
    r"\b[a-z0-9_-]+\.(?:pdf|doc|docx|xls|xlsx|jpg|png|txt)\.(?:exe|scr|bat|js|vbs|ps1|zip|rar|html|iso)\b",
    re.IGNORECASE,
)


def extract_attachment_features(
    raw_text: str,
    explicit_attachments: str | list[str] | None = None,
) -> dict[str, Any]:
    """Extract attachment counts and risky/double-extension flags from metadata or text."""
    filenames: list[str] = []
    if explicit_attachments:
        if isinstance(explicit_attachments, list):
            filenames.extend(str(a).strip() for a in explicit_attachments if a)
        elif isinstance(explicit_attachments, str):
            filenames.extend(x.strip() for x in re.split(r"[,;\n]+", explicit_attachments) if x.strip())

    text = raw_text or ""
    # Normalize spaced dots before extensions like "hplno 525 . xls" -> "hplno_525.xls"
    norm = re.sub(r"\s*\.\s*([a-z0-9]{2,6})\b", r".\1", text, flags=re.IGNORECASE)

    for match in ATTACHED_FILE_RE.findall(norm):
        filenames.append(match.strip())

    # Also detect standalone filenames with risky extensions if mentioned with attach keywords
    if re.search(r"\b(?:attach|attached|lampiran|enclosed|invoice|receipt)\b", norm, re.IGNORECASE):
        for candidate in FILENAME_EXT_RE.findall(norm):
            ext = candidate.rsplit(".", 1)[-1].lower()
            if ext in RISKY_EXTENSIONS or ext in {"pdf", "doc", "docx", "xls", "xlsx"}:
                filenames.append(candidate.strip())

    unique_files = list(dict.fromkeys(f.lower() for f in filenames if "." in f))
    extensions = [f.rsplit(".", 1)[-1] for f in unique_files]
    risky_attachment = any(ext in RISKY_EXTENSIONS for ext in extensions)
    has_double_extension = bool(DOUBLE_EXT_RE.search(norm)) or any(f.count(".") >= 2 and f.rsplit(".", 1)[-1] in RISKY_EXTENSIONS for f in unique_files)

    return {
        "num_attachments": len(unique_files),
        "risky_attachment": risky_attachment or has_double_extension,
        "has_double_extension": has_double_extension,
        "attachment_names": unique_files[:10],
    }
