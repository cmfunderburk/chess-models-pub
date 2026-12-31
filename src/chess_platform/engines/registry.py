"""Build engines from short spec strings, for the CLI, arena, and UI.

A spec is `name[:key=value,key=value,...]`:

    random                    random:seed=1
    greedy                    greedy:seed=1
    stockfish                 full strength; the caller's limits apply
    stockfish:skill=8         Skill Level 0-20
    stockfish:elo=1500        UCI_LimitStrength with UCI_Elo (1320-3190)
    stockfish:depth=1         fixed budget per move, overriding the caller's
                              limits (also nodes=..., movetime=... in seconds)
    uci:path=/path/to/engine  any UCI binary; other keys are set as UCI options
    transformer:path=...      single-pass Policy+Value transformer (`path=` accepts a file
                              path or a model ID in `data/models/`, e.g. `lp-8x4r`);
                              optional `top_k=N,loops=N,device=cpu|cuda|auto,bf16=0|1`,
                              `avoid_repetition=1` (don't repeat positions when winning)
    lc0:path=....npz          searchless Lc0 attention net (BT4); optional
                              `top_k=N,history=0|1,device=...`

"human" is not an engine. `is_human(spec)` lets callers check for it.
"""

from __future__ import annotations

from typing import Any

from ..config import resolve_model_path, stockfish_path
from .base import Engine, Limits
from .material import GreedyEngine
from .random_ import RandomEngine
from .uci import UciEngine

HUMAN = "human"
LIMIT_KEYS = {"depth", "nodes", "movetime"}


def parse_spec(spec: str) -> tuple[str, dict[str, str]]:
    name, _, rest = spec.strip().partition(":")
    params: dict[str, str] = {}
    for item in filter(None, rest.split(",")):
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"bad engine parameter {item!r} in {spec!r}: expected key=value")
        params[key.strip()] = value.strip()
    return name.lower(), params


def is_human(spec: str) -> bool:
    return parse_spec(spec)[0] == HUMAN


def make_engine(spec: str) -> Engine:
    name, params = parse_spec(spec)
    if name == "random":
        _check_keys(spec, params, {"seed"})
        return RandomEngine(seed=_int(params.get("seed")))
    if name == "greedy":
        _check_keys(spec, params, {"seed"})
        return GreedyEngine(seed=_int(params.get("seed")))
    if name == "stockfish":
        return _make_stockfish(spec, params)
    if name == "uci":
        if "path" not in params:
            raise ValueError(f"{spec!r}: uci engines need path=...")
        path = params.pop("path")
        fixed = _pop_limits(params)
        return UciEngine(path, options=dict(params), fixed_limits=fixed)
    if name == "transformer":
        _check_keys(
            spec,
            params,
            {
                "path",
                "model",
                "device",
                "top_k",
                "loops",
                "bf16",
                "q_blend",
                "q_top_k",
                "gate",
                "beta",
                "nodes",
                "c_puct",
                "policy_temp",
                "fpu",
                "batch_leaves",
                "puct_time",
                "compile",
                "int8_cpu",
                "avoid_repetition",
            },
        )
        raw_path = params.get("path") or params.get("model")
        if not raw_path:
            raise ValueError(f"{spec!r}: transformer engines need path=... (or model=<id>)")
        from .transformer_bot import TransformerBot

        return TransformerBot(
            resolve_model_path(raw_path),
            device=params.get("device", "auto"),
            top_k=int(params.get("top_k", 0)),
            loops=_int(params.get("loops")),
            bf16=params.get("bf16", "1") not in {"0", "false", "no"},
            q_blend=float(params.get("q_blend", 0.0)),
            q_top_k=int(params.get("q_top_k", 0)),
            gate=float(params.get("gate", 0.0)),
            beta=float(params.get("beta", 0.0)),
            nodes=int(params.get("nodes", 0)),
            c_puct=float(params.get("c_puct", 1.75)),
            policy_temp=float(params.get("policy_temp", 1.4)),
            fpu_reduction=float(params.get("fpu", 0.05)),
            batch_leaves=int(params.get("batch_leaves", 0)),
            puct_time=float(params.get("puct_time", 0.0)),
            compile_net=params.get("compile", "0") not in {"0", "false", "no"},
            int8_cpu=params.get("int8_cpu", "0") not in {"0", "false", "no"},
            avoid_repetition=params.get("avoid_repetition", "0") not in {"0", "false", "no"},
        )
    if name == "lc0":
        _check_keys(
            spec,
            params,
            {
                "path",
                "device",
                "top_k",
                "history",
                "nodes",
                "c_puct",
                "policy_temp",
                "fpu",
                "batch_leaves",
                "puct_time",
                "compile",
            },
        )
        if "path" not in params:
            raise ValueError(f"{spec!r}: lc0 engines need path=... (an extracted .npz)")
        from .lc0_bot import Lc0Bot

        return Lc0Bot(
            params["path"],
            device=params.get("device", "auto"),
            top_k=int(params.get("top_k", 0)),
            history=params.get("history", "1") not in {"0", "false", "no"},
            nodes=int(params.get("nodes", 0)),
            c_puct=float(params.get("c_puct", 1.75)),
            policy_temp=float(params.get("policy_temp", 1.4)),
            fpu_reduction=float(params.get("fpu", 0.05)),
            batch_leaves=int(params.get("batch_leaves", 0)),
            puct_time=float(params.get("puct_time", 0.0)),
            compile_net=params.get("compile", "0") not in {"0", "false", "no"},
        )
    if name == HUMAN:
        raise ValueError("'human' is a player, not an engine; check is_human() first")
    raise ValueError(f"unknown engine {name!r} in {spec!r}")


def _make_stockfish(spec: str, params: dict[str, str]) -> UciEngine:
    _check_keys(spec, params, {"skill", "elo", "threads", "hash"} | LIMIT_KEYS)
    options: dict[str, Any] = {}
    labels: list[str] = []
    if "skill" in params:
        options["Skill Level"] = int(params["skill"])
        labels.append(f"skill {params['skill']}")
    if "elo" in params:
        options["UCI_LimitStrength"] = True
        options["UCI_Elo"] = int(params["elo"])
        labels.append(f"elo {params['elo']}")
    if "threads" in params:
        options["Threads"] = int(params["threads"])
    if "hash" in params:
        options["Hash"] = int(params["hash"])
    fixed = _pop_limits(dict(params))
    if fixed:
        labels += [f"{k} {params[k]}" for k in ("depth", "nodes", "movetime") if k in params]
    engine = UciEngine(stockfish_path(), options=options, fixed_limits=fixed)
    if labels:
        engine.name = f"{engine.name} ({', '.join(labels)})"
    return engine


def _pop_limits(params: dict[str, str]) -> Limits | None:
    values = {k: params.pop(k) for k in list(params) if k in LIMIT_KEYS}
    if not values:
        return None
    return Limits(
        movetime=float(values["movetime"]) if "movetime" in values else None,
        depth=int(values["depth"]) if "depth" in values else None,
        nodes=int(values["nodes"]) if "nodes" in values else None,
    )


def _check_keys(spec: str, params: dict[str, str], allowed: set[str]) -> None:
    unknown = sorted(set(params) - allowed)
    if unknown:
        raise ValueError(
            f"{spec!r}: unknown parameter(s) {', '.join(unknown)} "
            f"(allowed: {', '.join(sorted(allowed)) or 'none'})"
        )


def _int(value: str | None) -> int | None:
    return int(value) if value is not None else None
