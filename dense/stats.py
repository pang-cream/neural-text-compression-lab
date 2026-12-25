"""Reproducible counts of the adaptive float parameter arrays.

These are allocated slots in the enabled branches. They include rows that a
particular input may never visit. Optimizer statistics, hidden activations,
count caches and lookup tables of fixed constants are not parameters.
"""


def adaptive_slots(packed):
    spec = packed["spec"]
    info = next((spec[k] for k in ("adaptive", "hint_context", "stream_mix") if k in spec), {})
    counters = dict(mixer=0, lexical=0, recurrent=0, spelling=0, quotient=0)
    if info and info.get("mix", True):
        f = info.get("features", 0)
        mem = info["memory"]
        table, dim = 32768, 128
        if "peer" in info or "stack" in info or info.get("mixer")=="lstm":
            dim = 336
        elif f >= 1 << 29:
            dim = 320
        elif f >= 1 << 28:
            dim = 304
        elif f >= 1 << 27:
            dim = 240
        elif f >= 2048:
            dim = 192
        elif f >= 128 or mem > 29:
            dim = 160
        elif not f:
            table, dim = 16384, 64
        mlp=info.get("stack",{}).get("mlp",0)
        if mlp:
            dim+=48
        counters["mixer"] = table * dim
        if f & 32:
            counters["mixer"] += 16 * (dim + 2)
        if f & 64:
            counters["mixer"] += 5 * 4096
        if f & 8388608:
            counters["mixer"] += 16 * (80 + dim)
        if info.get("mixer") in ("score","lstm"):
            counters["mixer"] += 24*(144+48)
        if f & 2048:
            width = 1 << info["depth"]
            codes = width * 6 + (1 << min(19, mem - 5)) + 1
            counters["lexical"] = codes * 128 + width * 129
        if f & 65536:
            counters["recurrent"] = (1 << info["depth"]) * 3 * 128
        if info.get("mixer")=="lstm":
            hidden=192 if mlp==256 else 160
            counters["recurrent"] += (1 << info["depth"])*(hidden*5+1) + 4*hidden*hidden
        if f & (1 << 29):
            counters["lexical"] += (1 << info["depth"]) * 7 * 64
        if mlp:
            counters["lexical"] += (11*(1<<info["depth"])+(1<<min(18,mem-6)))*mlp
        if "stack" in info:
            for key in ("mixer","lexical","recurrent"):
                counters[key]*=2+len(info["stack"].get("extra_policies",[]))
    if "variants" in packed["segments"]:
        # A majority stream, if used, finishes and frees its own model
        # before the main spelling stage starts. Report capacity per model.
        counters["spelling"] = (32768 * 192 + 16 * 194 if "form_span" in spec
                                else 24576 * 80)
        if spec.get("form_version",0)>=4:
            counters["spelling"] += 8192 * 128 + 24 * 129
    if spec.get("correction") == "adaptive":
        counters["quotient"] = 32768 * 192 + 16 * 194
    return counters
