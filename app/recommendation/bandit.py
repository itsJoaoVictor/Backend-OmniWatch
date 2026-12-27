"""
Contextual Bandit Beta-Binomial por funil (`affinity`, `discovery`, `surprise`).

Persiste contadores leves $(\alpha_c, \beta_c)$ dentro de `UserRecommendation.impressions["_bandit_arms"]`
sem exigir migration de banco.

Regras de feedback alinhadas com relevância graduada:
- `click`: conversão positiva leve (+0.5 em `alpha`)
- `add_to_list`: conversão positiva forte (+1.0 em `alpha`)
- `completed_high`: conversão máxima (+1.5 em `alpha`)
- `dismiss`: sinal negativo explícito (+1.0 em `beta`)
- `impression` sem clique: NEUTRO (nunca pune usuário que gostou mas não quis adicionar agora)
"""

import random
from typing import Any, Dict, Optional, Tuple

BANDIT_ARMS = ("affinity", "discovery", "surprise")

# Priors calibrados para partir exatamente em ~70% / 20% / 10%
DEFAULT_PRIORS: Dict[str, Tuple[float, float]] = {
    "affinity": (7.0, 3.0),
    "discovery": (2.0, 3.0),
    "surprise": (1.0, 3.0),
}

DEFAULT_WEIGHTS: Tuple[float, float, float] = (0.70, 0.20, 0.10)


def normalize_bandit_arms(raw: Optional[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    src = raw if isinstance(raw, dict) else {}
    for arm in BANDIT_ARMS:
        def_a, def_b = DEFAULT_PRIORS[arm]
        entry = src.get(arm)
        if isinstance(entry, dict):
            try:
                a = max(0.5, float(entry.get("alpha", def_a)))
                b = max(0.5, float(entry.get("beta", def_b)))
            except (TypeError, ValueError):
                a, b = def_a, def_b
        else:
            a, b = def_a, def_b
        out[arm] = {"alpha": round(a, 3), "beta": round(b, 3)}
    return out


def sample_explore_quotas(
    raw_arms: Optional[Dict[str, Any]],
    seed: Optional[str] = None,
) -> Tuple[float, float, float]:
    """
    Aplica Thompson Sampling sobre os braços Beta-Binomiais e devolve
    `(w_affinity, w_discovery, w_surprise)` normalizados com travas seguras:
    - affinity:  [0.55, 0.80]
    - discovery: [0.15, 0.35]
    - surprise:  [0.05, 0.15]
    """
    if not raw_arms or not isinstance(raw_arms, dict):
        return DEFAULT_WEIGHTS

    arms = normalize_bandit_arms(raw_arms)
    rng = random.Random(seed) if seed is not None else random.Random()

    sampled = {
        arm: rng.betavariate(arms[arm]["alpha"], arms[arm]["beta"])
        for arm in BANDIT_ARMS
    }
    # Combina prior base (70/20/10) com taxa amostrada para ajuste suave e estável
    raw_w_aff = DEFAULT_WEIGHTS[0] * (0.65 + 0.70 * sampled["affinity"])
    raw_w_disc = DEFAULT_WEIGHTS[1] * (0.50 + 1.50 * sampled["discovery"])
    raw_w_surp = DEFAULT_WEIGHTS[2] * (0.50 + 1.50 * sampled["surprise"])

    total = raw_w_aff + raw_w_disc + raw_w_surp
    if total <= 0:
        return DEFAULT_WEIGHTS

    w_disc = max(0.15, min(0.35, raw_w_disc / total))
    w_surp = max(0.05, min(0.15, raw_w_surp / total))
    w_aff = max(0.55, min(0.80, 1.0 - w_disc - w_surp))
    # Se w_aff atingiu teto/piso, reajusta apenas w_disc para somar exatamente 1.0 dentro dos limites
    if abs((w_aff + w_disc + w_surp) - 1.0) > 1e-6:
        w_disc = max(0.15, min(0.35, 1.0 - w_aff - w_surp))
    return (round(w_aff, 4), round(w_disc, 4), round(1.0 - round(w_aff, 4) - round(w_disc, 4), 4))


def update_bandit_arms(
    raw_arms: Optional[Dict[str, Any]],
    arm: str,
    event_type: str,
) -> Dict[str, Dict[str, float]]:
    """
    Atualiza `(alpha, beta)` do braço com escala graduada de relevância.
    Decai suavemente (`* 0.98`) quando `alpha + beta > 80` para manter plasticidade.
    """
    arms = normalize_bandit_arms(raw_arms)
    target_arm = arm if arm in BANDIT_ARMS else "affinity"
    ev = (event_type or "").strip().lower()

    if ev == "click":
        arms[target_arm]["alpha"] += 0.5
    elif ev == "add_to_list":
        arms[target_arm]["alpha"] += 1.0
    elif ev == "completed_high":
        arms[target_arm]["alpha"] += 1.5
    elif ev == "dismiss":
        arms[target_arm]["beta"] += 1.0
    else:
        # `impression` e outros eventos neutros nunca punem
        return arms

    a = arms[target_arm]["alpha"]
    b = arms[target_arm]["beta"]
    if (a + b) > 80.0:
        a = max(1.0, a * 0.98)
        b = max(1.0, b * 0.98)
    arms[target_arm] = {"alpha": round(a, 3), "beta": round(b, 3)}
    return arms
