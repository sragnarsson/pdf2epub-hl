"""Zero-PII synthetic multi-sender triage meta-task with unseen-sender distribution shift.

Mirrors the Gmail 13-Label Triage demo:
  - `split="train"` samples use known past domains.
  - `split="val"` samples introduce unseen future domains where sender memorization fails
    and only generalizable intent/header rules generalize—stress-testing `overfit_gap` detection!
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from hl.protocol import Sample

TRAIN_DOMAINS = {
    "Shipping": ["parcelco.com", "shopfast.com"],
    "Receipts": ["shopfast.com", "grocerly.com"],
    "Bills": ["bankone.com", "utilgrid.com"],
    "Auth & Alerts": ["bankone.com", "cloudid.com"],
    "Newsletters": ["dailybrief.io", "techdigest.io"],
    "AI & Dev": ["cloudid.com", "modelhub.ai"],
}

VAL_UNSEEN_DOMAINS = {
    "Shipping": ["newcarrier.net", "expressbox.co"],
    "Receipts": ["cornermart.co", "freshbasket.io"],
    "Bills": ["metroenergy.org", "cardbank.net"],
    "Auth & Alerts": ["cardbank.net", "ssoauth.io"],
    "Newsletters": ["weeklynotes.news", "macroletter.co"],
    "AI & Dev": ["gpucloud.ai", "devforge.dev"],
}

TEMPLATES = {
    "Shipping": ("Your package has shipped", "Tracking number arriving tomorrow", "shipping", False),
    "Receipts": ("Order confirmation & receipt", "Thank you for your purchase", "orders", False),
    "Bills": ("Monthly billing statement ready", "Payment due on the 15th via autopay", "billing", False),
    "Auth & Alerts": ("Security alert: new sign-in", "Your one-time verification code is below", "accounts", False),
    "Newsletters": ("This week in markets & tech", "Top stories and weekend reads", "digest", True),
    "AI & Dev": ("API release & model update", "New developer SDK and GPU benchmark notes", "developer", True),
}


def _build_split(domains_by_lbl: dict[str, list[str]], split: str, seed: int, per_lbl: int) -> list[Sample]:
    rng = random.Random(seed)
    samples: list[Sample] = []
    idx = 0
    for lbl, doms in domains_by_lbl.items():
        subj, snip, local, unsub = TEMPLATES[lbl]
        for _ in range(per_lbl):
            dom = rng.choice(doms)
            samples.append(
                Sample(
                    sample_id=f"{split}-{idx:03d}",
                    obs={
                        "root_domain": dom,
                        "from_local": local,
                        "subject": subj,
                        "snippet": snip,
                        "has_list_unsub": unsub,
                    },
                    target=lbl,
                    metadata={"split": split},
                )
            )
            idx += 1
    return samples


def load_dev_samples() -> list[Sample]:
    train = _build_split(TRAIN_DOMAINS, "train", seed=11, per_lbl=6)
    val = _build_split(VAL_UNSEEN_DOMAINS, "val", seed=22, per_lbl=4)
    return train + val


def load_golden_samples(_golden_path: Path) -> list[Sample]:
    return [
        Sample(
            sample_id="gold-triage-auth",
            obs={
                "root_domain": "bankone.com",
                "from_local": "accounts",
                "subject": "Security alert: new sign-in",
                "snippet": "Your one-time verification code",
                "has_list_unsub": False,
            },
            target="Auth & Alerts",
        ),
        Sample(
            sample_id="gold-triage-bill",
            obs={
                "root_domain": "utilgrid.com",
                "from_local": "billing",
                "subject": "Monthly billing statement ready",
                "snippet": "Payment due on the 15th",
                "has_list_unsub": False,
            },
            target="Bills",
        ),
    ]


def score_sample(sample: Sample, prediction: Any) -> tuple[bool, float, str | None]:
    if prediction == sample.target:
        return True, 1.0, None
    return False, 0.0, f"pred:{prediction}__target:{sample.target}"


def summarize_obs(obs: dict[str, Any]) -> dict[str, Any]:
    return {
        "root_domain": obs["root_domain"],
        "from_local": obs["from_local"],
        "has_list_unsub": int(bool(obs["has_list_unsub"])),
    }
