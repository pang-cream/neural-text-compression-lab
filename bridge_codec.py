"""Archive normalized text with a learned gap predictor, a context table, or zstd."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile
import time
from unicodedata import category

import numpy as np
import zstandard as zstd

from codec import HEADER, restore
from context_table import context_groups, first_occurrences, fit_interleaved, fit_labels, predict_labels
from corpus import tokenize
from separator_probe import expand_codepoints, splice_runs, split_codepoints, unpack_dictionary
from tokenizer import decode_codepoints, frequency_tokens, reorder_tokens
from dense.tree import POLICIES

MAGIC = b"BRIDGE01"
COMPACT_MAGIC = b"BRIDGE02"


def compress(data, level, threads=0):
    return zstd.ZstdCompressor(level=level, write_checksum=True, threads=threads).compress(data)


def unpack(data):
    return zstd.ZstdDecompressor().decompress(data, allow_extra_data=False)


def pack_payload(data, args):
    """Compress the token, anchor, or hint stream. Side metadata stays on zstd."""
    if args.payload_codec == "zstd":
        return compress(data, args.level, args.threads)
    if args.payload_codec not in ("lzma", "lzma4"):
        raise ValueError("This payload requires a separate entropy model")
    from concurrent.futures import ThreadPoolExecutor
    import lzma

    # A 16-bit stream has different distributions for its two byte positions.
    position_bits = 2 if memoryview(data).itemsize > 1 else 0

    def compress_part(source):
        filters = [dict(id=lzma.FILTER_LZMA2, preset=6, dict_size=1 << 25, lc=3, pb=position_bits)]
        return lzma.compress(source, filters=filters)

    view = memoryview(data).cast("B")
    if args.payload_codec == "lzma":
        return compress_part(view)
    step = (len(view) + 3) // 4
    with ThreadPoolExecutor(max_workers=min(4, args.threads)) as pool:
        parts = list(pool.map(compress_part, (view[i*step:(i+1)*step] for i in range(4))))
    return struct.pack("<4I", *map(len, parts)) + b"".join(parts)


def unpack_payload(data, spec, threads):
    codec = spec.get("payload_codec", "zstd")
    if codec == "zstd":
        return unpack(data)
    from concurrent.futures import ThreadPoolExecutor
    import lzma

    if codec == "lzma":
        return lzma.decompress(data)
    if codec != "lzma4" or len(data) < 16:
        raise ValueError("Unknown or truncated payload format")
    lengths = struct.unpack_from("<4I", data)
    if sum(lengths) + 16 != len(data):
        raise ValueError("Unexpected parallel payload length")
    pos = 16
    blocks = []
    for length in lengths:
        blocks.append(memoryview(data)[pos:pos+length])
        pos += length
    with ThreadPoolExecutor(max_workers=min(4, threads)) as pool:
        return b"".join(pool.map(lzma.decompress, blocks))


def save_archive(path, spec, parts):
    lengths = {name: len(data) for name, data in parts.items()}
    header = json.dumps(dict(spec=spec, segments=lengths), separators=(",", ":")).encode()
    magic = MAGIC
    if "compact" in spec:
        magic = COMPACT_MAGIC
        header = compress(header, 19)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(HEADER.pack(magic, len(header)))
            file.write(header)
            for payload in parts.values():
                file.write(payload)
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    lengths["header"] = HEADER.size + len(header)
    return lengths


def load_archive(path):
    with path.open("rb") as file:
        prefix = file.read(4)
        file.seek(0)
        size = path.stat().st_size
        if prefix == b"\x28\xb5\x2f\xfd":
            # Optional second pass over the entire archive. The original
            # container, including its own integrity checks, stays intact.
            content = unpack(file.read())
            return read_segments(BytesIO(content), len(content))
        return read_segments(file, size)


def read_segments(file, archive_size):
    prefix = file.read(HEADER.size)
    if len(prefix) != HEADER.size:
        raise ValueError("Truncated bridge archive header")
    magic, size = HEADER.unpack(prefix)
    if magic not in (MAGIC, COMPACT_MAGIC) or size > archive_size - HEADER.size:
        raise ValueError("Invalid bridge archive header")
    data = file.read(size)
    header = json.loads(unpack(data) if magic==COMPACT_MAGIC else data)
    segments = header["segments"]
    if any(not isinstance(n, int) or n < 0 for n in segments.values()):
        raise ValueError("Invalid segment length")
    if sum(segments.values()) != archive_size - file.tell():
        raise ValueError("Archive size differs from its header")
    parts = {name: file.read(length) for name, length in segments.items()}
    return header["spec"], parts


def corrections(actual, predicted, bits, symbols):
    wrong = actual != predicted
    dtype = np.dtype("u1" if ((symbols - 1) >> bits) <= 255 else "<u2")
    values = (actual[wrong] >> bits).astype(dtype)
    return np.packbits(wrong, bitorder="little").tobytes() + values.tobytes()


def apply_edits(predicted, edits, bits, symbols):
    mask_size = (len(predicted) + 7) // 8
    if len(edits) < mask_size:
        raise ValueError("Correction bitmap is truncated")
    mask = np.frombuffer(edits, dtype=np.uint8, count=mask_size)
    wrong = np.unpackbits(mask, bitorder="little", count=len(predicted)).view(bool)
    dtype = np.dtype("u1" if ((symbols - 1) >> bits) <= 255 else "<u2")
    values = np.frombuffer(edits, dtype=dtype, offset=mask_size)
    if len(values) != np.count_nonzero(wrong):
        raise ValueError("Correction count differs from bitmap")
    fixed = predicted.copy()
    original = (values.astype(np.uint32) << bits) | (predicted[wrong] & ((1 << bits) - 1))
    if np.any(original >= symbols):
        raise ValueError("Invalid correction")
    fixed[wrong] = original
    return fixed


def body_alphabet(vocab, spec):
    if spec.get("keep_separators"):
        return np.fromiter((not (chr(cp).isspace() or category(chr(cp)).startswith("P"))
                            for cp in vocab), dtype=bool, count=len(vocab))
    return np.arange(len(vocab)) != spec["marker_id"]


def accuracy(actual, predicted, body_ids):
    ok = actual == predicted
    body = body_ids[actual]
    correct = int(np.count_nonzero(ok))
    content = int(np.count_nonzero(body))
    content_ok = int(np.count_nonzero(ok & body))
    return dict(targets=len(actual), correct=correct, errors=len(actual) - correct,
                accuracy=correct / len(actual) if len(actual) else None,
                body_targets=content, body_correct=content_ok,
                body_errors=content - content_ok,
                separator_errors=len(actual) - content - correct + content_ok,
                body_accuracy=content_ok / content if content else None)


def pack_learned_stream(args, spec, parts, values, meta, report):
    import torch
    from bridge_inference import device_for, load_model, pack_model
    from stream_model import StreamGRU
    from stream_rans import code_stream

    checkpoint = torch.load(args.stream_checkpoint, map_location="cpu", weights_only=True)
    stream = checkpoint["spec"].copy()
    anchors = spec["layout"] != "all-codes"
    segment = "anchors" if anchors else "hints"
    if ((checkpoint["train"].get("stages") == "even anchors") != anchors or
            (not anchors and stream["bits"] != spec["model"]["hint_bits"]) or
            checkpoint["train"].get("permutation_sha256") != report.get("train", {}).get("permutation_sha256") or
            checkpoint["source_sha256"] != meta["normalized_sha256"]):
        raise ValueError("Train the causal model on the corresponding stream and corpus")
    if anchors:
        # Both halves of every visible token are encoded. The upper part is
        # unrelated to corrections of the unobserved odd-numbered tokens.
        parts["anchor_high"] = compress((values >> stream["bits"]).astype("u1"),
                                          args.level, args.threads)
        values = values & ((1 << stream["bits"]) - 1)
    if args.stream_block:
        stream["block"] = args.stream_block
    model = StreamGRU(**stream).eval().half()
    model.load_state_dict(checkpoint["state"])
    spec.update(stream_model=stream, stream_batch=args.stream_batch, stream_precision=args.stream_precision)
    if args.stream_cache:
        spec["cache_odds"] = args.stream_cache
    if args.stream_align != 1:
        spec["stream_align"] = args.stream_align
    if args.weight_layout != "packed":
        spec["weight_layout"] = args.weight_layout
    weights = pack_model(model, args.stream_precision, layout=args.weight_layout)
    load_model(model, weights, args.stream_precision, layout=args.weight_layout)
    if args.compress_weights:
        spec["compress_weights"] = True
    parts["stream_weights"] = compress(weights, args.level, args.threads) if args.compress_weights else weights
    if args.stream_mix:
        from dense.causal import code_mixed
        spec["stream_mix"] = dict(memory=args.stream_mix[0], rate=args.stream_mix[1])
        if args.features:
            spec["stream_mix"]["features"] = args.features
        parts[segment], seconds = code_mixed(model, device_for(args.device), len(values),
                                             args.stream_batch, spec["stream_mix"], source=values)
    else:
        parts[segment], seconds = code_stream(model, device_for(args.device), len(values),
                                              args.stream_batch, source=values, cache_odds=spec.get("cache_odds"),
                                              align=spec.get("stream_align", 1))
    report.update(stream_train=checkpoint["train"], stream_seconds=seconds,
                  stream_bits_per_token=(len(parts[segment]) + len(parts.get("anchor_high", b""))) * 8 / len(values))


def read_learned_stream(spec, parts, count, report):
    from bridge_inference import device_for, load_model
    from model import configure, runtime_signature
    from stream_model import StreamGRU
    from stream_rans import code_stream

    device = device_for(spec["runtime"]["device"])
    configure(device, spec["threads"], deterministic=True)
    if runtime_signature(device, spec["threads"]) != spec["runtime"]:
        raise ValueError("Use the same deployment device and runtime as the encoder")
    stream = spec["stream_model"]
    anchors = spec["layout"] != "all-codes"
    segment = "anchors" if anchors else "hints"
    if not anchors and stream["bits"] != spec["model"]["hint_bits"]:
        raise ValueError("Inconsistent low-bit and entropy models")
    model = StreamGRU(**stream).eval().half()
    from dense.compact import parameter_bytes
    data = parameter_bytes(spec,parts,"stream_weights")
    load_model(model, data, spec["stream_precision"],
               layout=spec.get("weight_layout", "packed"))
    if "stream_mix" in spec:
        from dense.causal import code_mixed
        values, seconds = code_mixed(model, device, count, spec["stream_batch"], spec["stream_mix"],
                                     payload=parts[segment])
    else:
        values, seconds = code_stream(model, device, count, spec["stream_batch"], payload=parts[segment],
                                      cache_odds=spec.get("cache_odds"), align=spec.get("stream_align", 1))
    if anchors:
        high = np.frombuffer(unpack(parts["anchor_high"]), dtype="u1")
        if high.size != count or np.any(high > ((spec["symbols"] - 1) >> stream["bits"])):
            raise ValueError("Invalid upper part of anchor IDs")
        values |= high.astype("<u2") << stream["bits"]
    report["stream_seconds"] = seconds
    report["stream_bits_per_token"] = (len(parts[segment]) + len(parts.get("anchor_high", b""))) * 8 / count
    return values


def encode_predictor(args, spec, parts, meta, vocab, tokens, report, checkpoint, raw):
    actual = tokens[1::2].copy()
    anchors = tokens[::2].copy()
    bits = 0
    hints = None
    entropy = None
    if args.mode == "prior":
        bits = args.hint_bits
        if (1 << bits) >= spec["symbols"]:
            raise ValueError("The hint must leave at least two possible characters")
        spec.update(model=dict(architecture="prior", hint_bits=bits), layout="all-codes")
        actual, anchors = tokens, None
        hints = actual & ((1 << bits) - 1)
        # With IDs sorted by frequency, quotient zero is always the most
        # frequent candidate sharing these bits. No trainable character model.
        predicted = hints.copy()
        report.update(hint_bits_per_target=bits, hint_raw_bits=len(hints) * bits)
        if args.payload_codec == "neural":
            started = time.perf_counter()
            from bridge_inference import device_for
            from model import configure, peak_mib, runtime_signature

            report["import_seconds"] = time.perf_counter() - started
            device = device_for(args.device)
            configure(device, args.threads, deterministic=True)
            spec.update(threads=args.threads, runtime=runtime_signature(device, args.threads))
            report["inference_seconds"] = 0.0
    elif args.mode == "table":
        spec["neighbors"] = args.neighbors
        begin = time.perf_counter()
        if args.native and args.layout == "joint":
            leaders = first_occurrences(anchors, len(actual), args.neighbors, args.threads)
            hints, predicted, stats = fit_interleaved(actual, leaders, spec["symbols"])
        else:
            order, groups, starts = context_groups(anchors, len(actual), args.neighbors)
            labels, stats = fit_labels(actual, order, groups, starts)
            predicted = predict_labels(labels, order, groups)
            if args.layout == "joint":
                hints = np.full(len(actual), spec["symbols"], dtype="<u2")
                hints[order[starts]] = labels
            else:
                parts["table"] = pack_payload(labels, args)
        report.update(table=stats, fit_seconds=time.perf_counter() - begin)
    else:
        from bridge_inference import device_for, load_model, neural_predict, pack_model
        from context_codec import build_model
        from model import peak_mib, runtime_signature

        model_spec = checkpoint["spec"]
        if (args.payload_codec == "neural" and
                model_spec.get("architecture") == "bridge" and model_spec.get("hint_bits")):
            raise ValueError("Neural payload coding needs frequency-ordered anchors or all low-bit codes")
        if (model_spec.get("architecture") not in ("bridge", "residue")
                or checkpoint["source_sha256"] != meta["normalized_sha256"]
                or model_spec["symbols"] != spec["symbols"]):
            raise ValueError("Use a bridge model fitted to this normalized corpus")
        device = device_for(args.device)
        spec.update(model=model_spec, precision=args.precision, batch=args.batch,
                    dtype="fp16", threads=args.threads)
        if args.compute != "fp16":
            spec["compute"] = args.compute
        model = build_model(model_spec, spec, device)
        model.load_state_dict(checkpoint["state"])
        plan = None
        if args.weight_plan:
            plan = json.loads(args.weight_plan.read_text())["bits"]
            spec.update(precision="mixed", weight_plan=plan)
        if args.weight_layout != "packed":
            spec["weight_layout"] = args.weight_layout
        parts["weights"] = pack_model(model, spec["precision"], plan, args.weight_layout)
        load_model(model, parts["weights"], spec["precision"], plan, args.weight_layout)
        if args.compress_weights:
            spec["compress_weights"] = True
            report["uncompressed_weight_bytes"] = len(parts["weights"])
            parts["weights"] = compress(parts["weights"], args.level, args.threads)
        spec["runtime"] = runtime_signature(device, args.threads)
        bits = model_spec.get("hint_bits", 0)
        if model_spec["architecture"] == "residue":
            actual = tokens
            anchors = None
            spec["layout"] = "all-codes"
        if bits:
            hints = actual & ((1 << bits) - 1)
            spec["hint_pad"] = model_spec["symbols"] & ((1 << bits) - 1)
            report["hint_bits_per_target"] = bits
            report["hint_raw_bits"] = len(hints) * bits
        if args.correction in ("rans","wide"):
            from bridge_rans import QuotientStream

            spec["correction"] = args.correction
            if args.temperature!=1.:
                spec["temperature"]=args.temperature
            entropy = QuotientStream(len(actual), bits, args.threads, actual=actual, wide=args.correction=="wide",
                                     temperature=args.temperature, symbols=spec["symbols"])
        predicted, seconds = neural_predict(model, anchors, hints, len(actual), spec, device, entropy)
        report.update(inference_seconds=seconds, peak_gpu_MiB=peak_mib(device),
                      train=checkpoint["train"])
        # The residual predictor is finished. Release its cuDNN scratch space
        # before starting the separate long-running entropy model.
        if args.payload_codec in ("context", "nncp") and device.type == "cuda":
            import torch
            del model
            torch.cuda.empty_cache()
    if args.payload_codec == "neural":
        pack_learned_stream(args, spec, parts, hints if anchors is None else anchors, meta, report)
        report["peak_gpu_MiB"] = peak_mib(device)
        report["primary_seconds"] = report["inference_seconds"]
        report["inference_seconds"] += report["stream_seconds"]
    elif args.payload_codec == "context":
        from dense.retained import encode as encode_retained
        if anchors is not None or hints is None:
            raise ValueError("Use a residue model or prior to compress retained IDs")
        encode_retained(args, spec, parts, raw, vocab, tokens, hints, report)
        report["primary_seconds"] = report.get("inference_seconds", 0.)
        report["inference_seconds"] = report["primary_seconds"] + report["stream_seconds"]
    elif args.payload_codec == "nncp":
        from online_payload import encode as encode_online
        if anchors is not None or not 9 <= bits <= 15:
            raise ValueError("NNCP expects a low-bit stream of 9 to 15 bits per position")
        parts["hints"] = encode_online(hints, 1 << bits, args.online_profile, spec, report)
        report["primary_seconds"] = report["inference_seconds"]
        report["inference_seconds"] += report["online_seconds"]
    elif anchors is None:
        parts["hints"] = pack_payload(hints.astype("u1" if bits <= 8 else "<u2"), args)
    elif hints is not None and args.layout == "joint":
        interleaved = tokens.copy()
        interleaved[1::2] = hints
        parts["joint"] = pack_payload(interleaved, args)
    else:
        parts["anchors"] = pack_payload(anchors, args)
        if hints is not None:
            dtype = "u1" if bits <= 8 else "<u2"
            parts["hints"] = pack_payload(hints.astype(dtype), args)
    if args.correction == "adaptive":
        from dense.quotient import arithmetic
        start = time.perf_counter()
        params = dict(memory=args.quotient_memory,rate=args.quotient_rate)
        spec.update(correction="adaptive",quotient=params)
        parts["edits"],predicted,_ = arithmetic(vocab,hints,bits,ids=actual,**params)
        report["quotient_seconds"] = time.perf_counter()-start
        report["inference_seconds"] = report.get("inference_seconds",0.) + report["quotient_seconds"]
    elif args.correction == "none":
        errors = int(np.count_nonzero(predicted != actual))
        if errors:
            raise ValueError(f"Cannot omit the correction stream. {errors} prediction errors remain")
        spec["correction"] = "none"
    elif entropy is not None:
        parts["edits"] = entropy.finish(hints)
    else:
        stream = corrections(actual, predicted, bits, spec["symbols"])
        parts["edits"] = compress(stream, args.level, args.threads)
    body = body_alphabet(vocab, spec)
    report.update(accuracy(actual, predicted, body))
    report["prediction_sha256"] = sha256(predicted).hexdigest()
    if anchors is None:
        report["odd_positions"] = accuracy(actual[1::2], predicted[1::2], body)


def encode(args):
    if args.archive.resolve().is_relative_to(args.source.resolve()):
        raise ValueError("The archive must be outside the source")
    if any(p and p.resolve() == args.archive.resolve()
           for p in (args.checkpoint, args.weight_plan, args.stream_checkpoint)):
        raise ValueError("The archive must not replace a checkpoint or weight plan")
    start = time.perf_counter()
    meta, raw = tokenize(args.source)
    if not raw:
        raise ValueError("Use a nonempty input")
    report = dict(mode=args.mode, source_bytes=len(raw), source_sha256=meta["sha256"])
    spec = dict(mode=args.mode, layout=args.layout, level=args.level)
    if args.normalized:
        spec["normalized_target"] = True
        report["target"] = "normalized"
    if args.payload_codec != "zstd":
        spec["payload_codec"] = args.payload_codec
    parts = {}
    if args.mode == "zstd":
        parts["raw"] = compress(raw, args.level, args.threads)
    else:
        if args.normalized:
            # The placeholder itself is part of the output. Never collect or
            # expand the original separator runs in this archive format.
            normalized = raw
            meta = dict(meta, normalized_sha256=meta["sha256"], marker=args.marker_codepoint)
        elif args.keep_separators:
            normalized = raw
            meta = dict(meta, normalized_sha256=meta["sha256"])
            spec["keep_separators"] = True
        else:
            meta, normalized, parts["dictionary"], parts["separators"] = split_codepoints(meta, raw, args.level)
        vocab, tokens = frequency_tokens(normalized)
        extras = None
        if args.fold and args.mode == "tokens":
            from dense.variants import fold, variant_stream
            t = time.perf_counter()
            vocab, tokens, forms, extras = fold(vocab, tokens, args.fold)
        if args.article_order=="trigram":
            # Derive the order before any vocabulary permutations. Only the
            # compact index and the selected method accompany the archive.
            from dense.ordering import make_index
            args.prepared_order=make_index(tokens,raw,args.articles,args.article_order)
            spec["article_order"]=args.article_order
        if args.stack_policy:
            from dense.permutation import permute
            secondary=[permute(vocab,tokens,args.direct_symbols,policy,extras)[0]
                       for policy in (args.stack_policy,*args.extra_policy)]
        if args.order_policy and not args.phrases and args.mode == "tokens":
            from dense.permutation import permute
            vocab, tokens, extras = permute(vocab, tokens, args.direct_symbols, args.order_policy, extras)
            spec["order_policy"] = args.order_policy
        if args.stack_policy:
            from dense.stack import encode_map
            count=len(extras) if extras is not None else len(vocab)
            maps=[encode_map(vocab,alt,count,args.direct_symbols) for alt in secondary]
            if args.extra_policy:
                from dense.ensemble import bundle
                parts["tree_map"]=bundle(maps)
            else:
                parts["tree_map"]=maps[0]
        if args.fold and args.mode == "tokens":
            version = args.form_version or (3 if args.form_split else 2)
            parts["variants"] = variant_stream(tokens, vocab, args.variant_memory,
                                               variants=forms, extras=extras, marker=args.marker_codepoint,
                                               span=args.form_span, rate=args.form_rate, side=parts,
                                               split=args.form_split, form_version=version,
                                               metrics=report.setdefault("spelling",{}) if args.form_preview else None)
            if args.form_span is not None:
                spec.update(form_span=args.form_span,form_rate=args.form_rate,
                            form_version=version)
                if args.form_split:
                    report["form_split_percent"]=args.form_split
            spec.update(fold=args.fold, variant_memory=args.variant_memory, bases=len(extras))
            report["variant_seconds"] = time.perf_counter()-t
            del forms
        checkpoint = None
        if args.mode == "bridge":
            imported = time.perf_counter()
            import torch

            report["import_seconds"] = time.perf_counter() - imported
            checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
            if "vocabulary_order" in checkpoint:
                vocab, tokens = reorder_tokens(vocab, tokens, checkpoint["vocabulary_order"])
        if len(vocab) > 65535 or len(tokens) < 2:
            raise ValueError("This prototype supports 2+ tokens and up to 65,535 symbols")
        if args.normalized and any(cp != meta["marker"] and
                                   (chr(cp).isspace() or category(chr(cp)).startswith("P")) for cp in vocab):
            raise ValueError("Expected a pre-normalized input. Check the marker or preprocessing")
        markers = np.flatnonzero(vocab == meta.get("marker", -1))
        spec.update(symbols=len(vocab), tokens=len(tokens),
                    marker_id=int(markers[0]) if markers.size else -1)
        report.update(normalized_bytes=len(normalized), tokens=len(tokens))
        parts["vocab"] = compress(vocab, 3)
        if args.mode == "tokens" and args.payload_codec in ("nncp", "context"):
            from dense.adaptive import encode as adaptive_encode
            adaptive_encode(args, spec, parts, raw, tokens, report)
        elif args.mode == "tokens":
            parts["tokens"] = pack_payload(tokens, args)
        else:
            encode_predictor(args, spec, parts, meta, vocab, tokens, report, checkpoint, raw)
    parts["manifest"] = compress(json.dumps(meta, separators=(",", ":"), ensure_ascii=False).encode(), 3)
    if args.compact:
        from dense.compact import shrink
        shrink(spec, parts, report)
    lengths = save_archive(args.archive, spec, parts)
    elapsed = (time.perf_counter() - start - report.get("import_seconds", 0.0)
               + report.get("trace_seconds", 0.0) - report.get("trace_wait_seconds",0.0))
    report.update(segments=lengths, spec=spec, archive_bytes=sum(lengths.values()),
                  ratio=sum(lengths.values()) / len(raw), seconds=elapsed, MB_s=len(raw) / elapsed / 1e6)
    if args.follow_trace:
        from dense.adaptive import pipeline_clock
        pipeline_clock((args.use_trace,args.peer_trace,args.stack_trace),report,time.time())
    return report


def decode_predictor(spec, parts, report, args, vocab):
    whole = spec["layout"] == "all-codes"
    count = spec["tokens"] if whole else spec["tokens"] // 2
    bits = spec.get("model", {}).get("hint_bits", 0)
    hints = None
    entropy = None
    if spec.get("payload_codec") == "neural":
        if (spec["mode"] not in ("bridge", "prior") or whole != bool(bits)
                or (not whole and "anchor_high" not in parts)):
            raise ValueError("Invalid neural payload")
        imported = time.perf_counter()
        import bridge_inference
        import stream_rans
        import stream_model
        report["import_seconds"] = time.perf_counter() - imported
        if whole:
            anchors = np.empty(0, dtype="<u2")
            hints = read_learned_stream(spec, parts, count, report)
        else:
            anchors = read_learned_stream(spec, parts, spec["tokens"] - count, report)
    elif spec.get("payload_codec") == "context":
        from dense.retained import decode as decode_retained
        anchors = np.empty(0, dtype="<u2")
        hints = decode_retained(spec, parts, vocab, report)
    elif spec.get("payload_codec") == "nncp":
        if not whole or spec["mode"] != "bridge":
            raise ValueError("Invalid online stream")
        from online_payload import decode as decode_online
        anchors = np.empty(0, dtype="<u2")
        hints = decode_online(parts["hints"], spec, report)
    elif "joint" in parts:
        joined = np.frombuffer(unpack_payload(parts["joint"], spec, args.threads), dtype="<u2")
        if len(joined) != spec["tokens"]:
            raise ValueError("Incorrect joint stream length")
        anchors, hints = joined[::2].copy(), joined[1::2].copy()
    else:
        anchors = (np.empty(0, dtype="<u2") if whole else
                   np.frombuffer(unpack_payload(parts["anchors"], spec, args.threads), dtype="<u2"))
        if bits:
            hints = np.frombuffer(unpack_payload(parts["hints"], spec, args.threads),
                                  dtype="u1" if bits <= 8 else "<u2")
    if anchors.size != spec["tokens"] - count or np.any(anchors >= spec["symbols"]):
        raise ValueError("Invalid visible character stream")
    if spec["mode"] == "prior":
        if not whole or not bits or hints is None or len(hints) != count or np.any(hints >= (1 << bits)):
            raise ValueError("Invalid low-bit stream")
        predicted = hints.astype("<u2")
        if "hint_context" in spec:
            report["inference_seconds"] = report["stream_seconds"]
        elif "stream_seconds" in report:
            from model import peak_mib
            report.update(inference_seconds=report["stream_seconds"],
                          peak_gpu_MiB=peak_mib(bridge_inference.device_for(spec["runtime"]["device"])))
    elif spec["mode"] == "table":
        begin = time.perf_counter()
        if args.native and hints is not None:
            leaders = first_occurrences(anchors, count, spec["neighbors"], args.threads)
            predicted = hints[leaders]
        else:
            order, groups, starts = context_groups(anchors, count, spec["neighbors"])
            if hints is not None:
                labels = hints[order[starts]]
            else:
                labels = np.frombuffer(unpack_payload(parts["table"], spec, args.threads), dtype="<u2")
            predicted = predict_labels(labels, order, groups)
        report["inference_seconds"] = time.perf_counter() - begin
    else:
        imported = time.perf_counter()
        from bridge_inference import device_for, load_model, neural_predict
        from context_codec import build_model
        from model import peak_mib, runtime_signature

        report["import_seconds"] = report.get("import_seconds", 0.0) + time.perf_counter() - imported
        device = device_for(spec["runtime"]["device"])
        model = build_model(spec["model"], spec, device)
        if runtime_signature(device, spec["threads"]) != spec["runtime"]:
            raise ValueError("Use the same deployment device and runtime as the encoder")
        from dense.compact import parameter_bytes
        weights = parameter_bytes(spec,parts,"weights")
        load_model(model, weights, spec["precision"], spec.get("weight_plan"), spec.get("weight_layout", "packed"))
        if spec.get("correction") in ("rans","wide"):
            from bridge_rans import QuotientStream

            entropy = QuotientStream(count, bits, args.threads, payload=parts["edits"],
                                     wide=spec["correction"]=="wide",temperature=spec.get("temperature",1.),
                                     symbols=spec["symbols"])
        predicted, seconds = neural_predict(model, anchors, hints, count, spec, device, entropy)
        if "stream_seconds" in report or "online_seconds" in report:
            report["primary_seconds"] = seconds
            seconds += report.get("stream_seconds", 0.) + report.get("online_seconds", 0.)
        report.update(inference_seconds=seconds, peak_gpu_MiB=peak_mib(device))
    if spec.get("correction") == "adaptive":
        if spec["mode"] != "prior" or not whole:
            raise ValueError("Adaptive quotient requires all remainders")
        from dense.quotient import arithmetic
        start = time.perf_counter()
        _,predicted,adaptive_ids = arithmetic(vocab,hints,bits,blob=parts["edits"],**spec["quotient"])
        report["quotient_seconds"] = time.perf_counter()-start
        report["inference_seconds"] = report.get("inference_seconds",0.) + report["quotient_seconds"]
    if np.any(predicted >= spec["symbols"]):
        raise ValueError("Prediction outside vocabulary")
    if spec.get("correction") == "none":
        if "edits" in parts:
            raise ValueError("Unexpected corrections in an exact-prediction archive")
        fixed = predicted
    elif spec.get("correction") == "adaptive":
        fixed = adaptive_ids
    elif entropy is not None:
        fixed = entropy.finish(hints)
    elif spec.get("correction", "bitmap") == "bitmap":
        fixed = apply_edits(predicted, unpack(parts["edits"]), bits, spec["symbols"])
    else:
        raise ValueError("Unknown correction format")
    if np.any(fixed >= len(vocab)):
        raise ValueError("Corrected value outside the vocabulary")
    body = body_alphabet(vocab, spec)
    report.update(accuracy(fixed, predicted, body))
    report["prediction_sha256"] = sha256(predicted).hexdigest()
    if whole:
        report["odd_positions"] = accuracy(fixed[1::2], predicted[1::2], body)
        return fixed, predicted
    tokens = np.empty(spec["tokens"], dtype="<u2")
    tokens[::2] = anchors
    tokens[1::2] = fixed
    return tokens, predicted


def decode(args):
    start = time.perf_counter()
    spec, parts = load_archive(args.archive)
    if getattr(args,"save_models",None):
        if spec.get("payload_codec")!="nncp" or "stack" not in spec.get("adaptive",{}):
            raise ValueError("--save-models requires the three-Transformer codec")
        dest=args.save_models.resolve()
        if dest.exists() or dest.is_relative_to(args.output.resolve()) or args.output.resolve().is_relative_to(dest):
            raise ValueError("Use a separate, new directory for research snapshots")
    meta = json.loads(unpack(parts["manifest"]))
    report = dict(mode=spec["mode"], bytes=meta["bytes"], sha256=meta["sha256"])
    predicted = None
    form_predictions = None
    baseline_predictions = None
    if spec["mode"] == "zstd":
        raw = unpack(parts["raw"])
    else:
        from dense.compact import vocab_array
        vocab = vocab_array(spec,parts)
        if spec["mode"] == "tokens" and "adaptive" in spec:
            from dense.adaptive import decode as adaptive_decode
            tokens, predicted = adaptive_decode(args, spec, parts, report)
            if "fold" in spec:
                from dense.variants import variant_stream
                started = time.perf_counter()
                metrics = report.setdefault("spelling",{}) if args.form_preview else None
                tokens = variant_stream(tokens, vocab, spec["variant_memory"], payload=parts["variants"],
                                        metrics=metrics, marker=meta["marker"],span=spec.get("form_span"),
                                        rate=spec.get("form_rate",20), side=parts,
                                        form_version=spec.get("form_version",1))
                if metrics is not None:
                    form_predictions = metrics.pop("predictions")
                    baseline_predictions = metrics.pop("baseline_predictions", None)
                report["variant_seconds"] = time.perf_counter()-started
        elif spec["mode"] == "tokens":
            tokens = np.frombuffer(unpack_payload(parts["tokens"], spec, args.threads), dtype="<u2")
        elif spec["mode"] in ("table", "bridge", "prior"):
            tokens, predicted = decode_predictor(spec, parts, report, args, vocab)
        else:
            raise ValueError("Unknown predictor")
        if len(vocab) != spec["symbols"] or len(tokens) != spec["tokens"] or np.any(tokens >= len(vocab)):
            raise ValueError("Invalid character stream")
        identity = spec.get("keep_separators", False) or spec.get("normalized_target", False)
        dictionary = b"" if identity else unpack(parts["dictionary"])
        packed = b"" if identity else unpack(parts["separators"])
        continuation = meta.get("separator_format") == "continuation-bit"
        if args.fast_utf8 and (continuation or identity):
            from bridge_text import restore_utf8

            data, raw = restore_utf8(vocab, tokens, -1 if identity else spec["marker_id"], dictionary, packed,
                                     meta["bytes"], args.threads)
            report["fast_utf8"] = True
        else:
            data = decode_codepoints(vocab, tokens)
            if identity:
                raw = data
            elif continuation:
                raw_chars = expand_codepoints(vocab[tokens], meta["marker"], dictionary, packed)
                text = raw_chars.tobytes().decode("utf-32-le", "surrogatepass")
                raw = text.encode("utf-8", "surrogateescape")
            else:
                words = unpack_dictionary(dictionary)
                runs = np.frombuffer(packed, dtype=meta["dtype"])
                raw = splice_runs(data.decode("utf-8", "surrogateescape"), words, runs, chr(meta["marker"]))
        if sha256(data).hexdigest() != meta["normalized_sha256"]:
            raise ValueError("Normalized SHA-256 mismatch")
    if len(raw) != meta["bytes"]:
        raise ValueError("Recovered byte count differs from manifest")
    before_write = time.perf_counter()
    restore(meta, memoryview(raw), args.output)
    imports = report.get("import_seconds", 0.0)
    elapsed = time.perf_counter() - start - imports
    report.update(seconds=elapsed, MB_s=len(raw) / elapsed / 1e6,
                  memory_seconds=before_write - start - imports)
    if args.samples and "adaptive" in spec:
        from character_samples import sample_text
        # For an escaped first token there is no unique single-character
        # prediction. Show a placeholder instead of using the true group.
        alphabet = np.append(vocab, np.uint32(0x25a1))
        phrases = isinstance(predicted, tuple)
        alternatives = report.pop("_other_guesses", ())
        view = tokens if predicted is None or phrases else predicted
        if form_predictions is not None:
            rows = sample_text(alphabet, tokens, form_predictions, args.samples, include_errors=True)
        else:
            rows = sample_text(alphabet, tokens, view, args.samples)
        for row in rows:
            row["preview"] = "online" if predicted is not None else "restored"
            if baseline_predictions is not None:
                at=row["token_offset"]
                before=baseline_predictions[at:at+row["size"]]
                row["before_pairs"]=alphabet[before].tobytes().decode("utf-32-le","replace")
            if predicted is not None and spec.get("fold"):
                row["preview"] = "online-base"
            if form_predictions is not None:
                if predicted is None:
                    row["preview"] = "form"
                else:
                    row["spelling"] = row["predicted"]
                    row["spelling_edits"] = {k:row.pop(k) for k in tuple(row) if k.startswith("aligned_")}
                    if not phrases:
                        at = row["token_offset"]
                        row["predicted"] = alphabet[view[at:at+row["size"]]].tobytes().decode("utf-32-le","replace")
            if phrases:
                timeline, words = predicted
                offset = row["token_offset"]
                ids = timeline[offset:offset+row["size"]]
                shown = [idx for word in ids if word >= 0
                         for idx in (words[word] if word < len(words) else (len(vocab),))]
                row["predicted"] = alphabet[np.asarray(shown,dtype=int)].tobytes().decode("utf-32-le","replace")
                row["preview"] = "phrase"
            if alternatives:
                at = row["token_offset"]
                row["alternative_predictions"] = [
                    alphabet[g[at:at+row["size"]]].tobytes().decode("utf-32-le","replace")
                    for g in alternatives]
            if "marker" in meta:
                for key in ("restored","predicted","spelling","before_pairs"):
                    if key in row:
                        row[key] = row[key].replace(chr(meta["marker"]), "〈分隔〉")
                if alternatives:
                    row["alternative_predictions"] = [s.replace(chr(meta["marker"]), "〈分隔〉")
                                                      for s in row["alternative_predictions"]]
        report["samples"] = rows
    elif predicted is not None:
        if report.get("inference_seconds"):
            report["inference_MB_s"] = len(raw) / report["inference_seconds"] / 1e6
        if args.samples:
            from character_samples import sample_text

            if spec["layout"] == "all-codes":
                view = predicted
            else:
                view = tokens.copy()
                view[1::2] = predicted
            samples = sample_text(vocab, tokens, view, args.samples, include_errors=True)
            if "marker" in meta:
                for row in samples:
                    for key in ("restored", "predicted"):
                        row[key] = row[key].replace(chr(meta["marker"]), "〈分隔〉")
            report["samples"] = samples
    return report


def repack(args):
    """Losslessly re-code verified sections, charging the original encoder as well."""
    from dense.compact import shrink
    started = time.perf_counter()
    if args.archive.resolve() in (args.base.resolve(), args.previous.resolve()):
        raise ValueError("Keep the base archive and the source report")
    result = json.loads(args.previous.read_text())
    packed = result["encode"]
    verification = result["verification"]
    spec, parts = load_archive(args.base)
    digest = sha256(args.base.read_bytes()).hexdigest()
    if (not verification["verified"] or packed["spec"] != spec or "compact" in spec or
            verification["sha256"] != packed["source_sha256"] or
            packed["archive_bytes"] != args.base.stat().st_size or
            sum(packed["segments"].values()) != packed["archive_bytes"] or
            any(packed["segments"].get(k) != len(v) for k,v in parts.items()) or
            json.loads(unpack(parts["manifest"]))["sha256"] != verification["sha256"] or
            packed.get("archive_sha256",digest) != digest):
        raise ValueError("Repack requires the corresponding verified plain archive and report")
    shrink(spec, parts, packed)
    lengths = save_archive(args.archive, spec, parts)
    extra = time.perf_counter()-started
    seconds = packed["seconds"]+extra
    packed.update(base_archive_sha256=digest, base_archive_bytes=packed["archive_bytes"],
                  base_process_seconds=packed.pop("process_seconds", packed["seconds"]),
                  base_encode_seconds=packed["seconds"], repack_seconds=extra,
                  segments=lengths, spec=spec, archive_bytes=sum(lengths.values()),
                  archive_sha256=sha256(args.archive.read_bytes()).hexdigest(),
                  ratio=sum(lengths.values())/packed["source_bytes"], seconds=seconds,
                  MB_s=packed["source_bytes"]/seconds/1e6)
    return packed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    enc = sub.add_parser("encode")
    enc.add_argument("source", type=Path)
    enc.add_argument("archive", type=Path)
    enc.add_argument("--mode", choices=("zstd", "tokens", "table", "prior", "bridge"), required=True)
    enc.add_argument("--hint-bits", type=int, default=11, choices=range(1, 16),
                     help="low-bit width of the frequency-only control")
    enc.add_argument("--neighbors", type=int, default=4, choices=range(1, 9))
    enc.add_argument("--checkpoint", type=Path)
    enc.add_argument("--precision", choices=("fp16", "int8", "int7", "int6", "int5", "int4"), default="int8")
    enc.add_argument("--weight-layout", choices=("packed", "symbols"), default="packed",
                     help="bit pack integers or separately entropy-code the signed values and FP16 peaks")
    enc.add_argument("--compute", choices=("fp16", "bf16", "fp32"), default="fp16",
                     help="arithmetic for the character predictor after loading its stored weights")
    enc.add_argument("--weight-plan", type=Path, help="override uniform precision with calibrated bit widths")
    enc.add_argument("--compress-weights", action="store_true",
                     help="compress quantized weights and their scales with the selected zstd level")
    enc.add_argument("--quotient-rate",type=int,default=5)
    enc.add_argument("--quotient-memory",type=int,default=24)
    enc.add_argument("--correction", choices=("bitmap", "rans", "wide", "adaptive", "none"), default="bitmap",
                     help="use a bitmap, code the quotient, or require exact predictions with no edits")
    enc.add_argument("--temperature", type=float,default=1.,help="rANS softmax temperature for the quotient")
    enc.add_argument("--batch", type=int, default=256)
    enc.add_argument("--layout", choices=("joint", "split"), default="joint")
    representation = enc.add_mutually_exclusive_group()
    representation.add_argument("--keep-separators", action="store_true",
                                help="model original characters, including all spaces and punctuation")
    representation.add_argument("--normalized", action="store_true",
                                help="treat the already normalized file, including markers, as final output")
    enc.add_argument("--marker-codepoint", type=int, default=30,
                     help="decimal codepoint of the marker in --normalized input (default U+001E)")
    enc.add_argument("--level", type=int, default=9)
    enc.add_argument("--compact", action="store_true",
                     help="entropy-code Unicode membership, permutations, weights and JSON header")
    enc.add_argument("--payload-codec", choices=("zstd", "lzma", "lzma4", "neural", "nncp", "context"), default="zstd",
                     help="compress IDs using zstd, LZMA2, parallel LZMA2 or a causal model")
    enc.add_argument("--stream-checkpoint", type=Path, help="GRU for coding retained anchors or low bits")
    from online_payload import PROFILES
    enc.add_argument("--online-profile", choices=tuple(PROFILES), default="medium")
    enc.add_argument("--articles", type=Path, help="optional original directory for topic reordering")
    enc.add_argument("--article-order",choices=("pair","trigram"),default="pair",
                     help="encoder-only article sequence search")
    enc.add_argument("--fold", choices=("han", "case"),
                     help="share a base ID across Chinese script variants or additionally Latin case")
    enc.add_argument("--variant-memory", type=int, default=24, help="log2 table size for spelling probabilities")
    enc.add_argument("--form-span", type=int, help="spelling mixer, 0 for sequential, -N for anchors, N for majority bits")
    enc.add_argument("--form-rate", type=int, default=20, help="spelling model learning rate times 10000")
    enc.add_argument("--form-version",type=int,choices=(3,4,5),
                     help="split by script, add repeated phrases (4) or also send pair indicators (5)")
    enc.add_argument("--form-split", type=int, default=0,
                     help="first pass selection with --form-span 0. Use 1..50 for minority share, "
                          "51..100 for agreement with nearby script, in percent")
    enc.add_argument("--order-policy", choices=("cluster","bands","unicode","script",*POLICIES),
                     help="reorder the directly coded vocabulary by context or character family")
    enc.add_argument("--reverse", action="store_true", help="model the symbol stream in reverse reading order")
    enc.add_argument("--phrases", type=int, default=0, help="maximum number of batched pair merges")
    enc.add_argument("--phrase-score", choices=("pmi","count"), default="pmi")
    enc.add_argument("--features", type=int, default=0,
                     help="additional causal contexts and calibration options, specified as a bit mask")
    enc.add_argument("--direct-symbols", type=int, choices=(256,512,1024,2048,4096,8192), default=4096)
    enc.add_argument("--mix-memory", type=int, default=27, help="base-2 logarithm of adaptive hash slots")
    enc.add_argument("--mix-rate", type=int, default=25, help="online logistic learning rate multiplied by 10000")
    enc.add_argument("--mixer", choices=("classic","score","lstm"),default="classic",
                     help="optional likelihood calibration with or without a CPU LSTM")
    enc.add_argument("--stack-policy", choices=("cluster","bands","unicode","script",*POLICIES),
                     help="bits-back mixture with another vocabulary over the same symbols")
    enc.add_argument("--extra-policy",action="append",default=[],
                     choices=("cluster","bands","unicode","script",*POLICIES),
                     help="additional CPU vocabularies after --stack-policy, up to six")
    enc.add_argument("--stack-trace",type=Path,help="third Transformer encoder in the alternate vocabulary")
    enc.add_argument("--lexical-mlp", action="store_true",
                     help="enable residual feed-forward embeddings in each vocabulary model")
    enc.add_argument("--bit-budget", action="store_true",
                     help="report conditional bit costs by character group during CPU or trace encoding")
    enc.add_argument("--use-trace", type=Path, help="reuse and verify a timed encoder pass by dense.prepare")
    enc.add_argument("--follow-trace", action="store_true",
                     help="allow a running dense.prepare job to append probabilities while mixing")
    enc.add_argument("--peer-trace", type=Path, help="combine a second NNCP encoder trace of the same symbols")
    enc.add_argument("--primary-percent", type=int, default=68, help="per-symbol mixture prior for two online models")
    enc.add_argument("--no-mix", action="store_true", help="use the online Transformer alone for direct tokens")
    enc.add_argument("--stream-precision", choices=("fp16", "int8", "int7", "int6", "int5", "int4"), default="int8")
    enc.add_argument("--stream-batch", type=int, default=16384, help="independent causal blocks per batch")
    enc.add_argument("--stream-align", type=int, choices=(1, 4, 8, 16, 32, 64, 128, 256), default=1,
                     help="pad the last causal batch for GPU alignment without coding any padding")
    enc.add_argument("--stream-block", type=int, default=0, help="override the causal training block length")
    enc.add_argument("--stream-cache", type=int, nargs=8, help="1024 times copy odds for matched suffixes")
    enc.add_argument("--stream-mix", type=int, nargs=2, metavar=("MEMORY_LOG2", "RATE"),
                     help="replace CUDA rANS with adaptive CPU mixing of context and causal GRU probabilities")
    enc.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    dec = sub.add_parser("decode")
    dec.add_argument("archive", type=Path)
    dec.add_argument("output", type=Path)
    dec.add_argument("--samples", type=int, default=0)
    dec.add_argument("--save-models",type=Path,help="write final online Transformer tensors for analysis only")
    dec.add_argument("--fast-utf8", action="store_true", help="parallel UTF-8 and separator expansion")
    rep = sub.add_parser("repack", help="compact a previously verified archive without model fitting")
    rep.add_argument("base", type=Path)
    rep.add_argument("previous", type=Path)
    rep.add_argument("archive", type=Path)
    for child in (enc, dec):
        child.add_argument("--native", action="store_true", help="use the compiled context index")
        child.add_argument("--form-preview", action="store_true",
                           help="evaluate original spelling given known base characters and previous spellings")
        child.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.command == "repack":
        print(json.dumps(repack(args),ensure_ascii=False))
        return
    if args.threads < 1:
        parser.error("use positive threads")
    if args.command == "encode":
        if "int7" in (args.precision, args.stream_precision):
            args.weight_layout = "symbols"
        if args.weight_layout == "symbols":
            args.compress_weights = True
        if not 0 <= args.marker_codepoint <= 0x10ffff:
            parser.error("invalid marker codepoint")
        if args.mode == "bridge" and args.checkpoint is None:
            parser.error("bridge needs --checkpoint")
        if args.mode != "bridge" and args.weight_plan:
            parser.error("a weight plan requires the bridge mode")
        retained = args.mode in ("bridge", "prior") and args.payload_codec == "context"
        adaptive = retained or (args.mode == "tokens" and args.payload_codec in ("context", "nncp"))
        if args.bit_budget and not (args.payload_codec == "context" or args.use_trace):
            parser.error("Use --bit-budget with the CPU mixer or a completed encoder trace")
        if args.payload_codec == "nncp" and (args.mode not in ("bridge","tokens") or args.device != "cuda"):
            parser.error("Use a CUDA residue or direct token model for NNCP")
        if args.payload_codec == "context" and not adaptive:
            parser.error("Use --mode tokens, bridge or prior for context mixing")
        if adaptive and (not args.normalized or not 15 <= args.mix_memory <= 31 or not 1 <= args.mix_rate <= 500):
            parser.error("Use --normalized, 15..31 memory bits and a rate of 1..500 for direct mixing")
        if args.mix_memory > 29 and (not args.features or args.no_mix):
            parser.error("30..31 memory bits require an extended mixer with AVX2")
        if (args.use_trace or args.no_mix) and not (adaptive and args.payload_codec == "nncp"):
            parser.error("Trace reuse or plain online coding requires --mode tokens --payload-codec nncp")
        if args.follow_trace and (args.no_mix or not args.use_trace):
            parser.error("Use --follow-trace with a running --use-trace and a mixer")
        if args.peer_trace and (not args.use_trace or not (1 <= args.primary_percent <= 99)
                                or not (1 << 28) <= args.features < (1 << 29)):
            parser.error("A paired encoder requires a primary trace, typed contexts and a prior from 1 to 99")
        if args.articles and (not adaptive or args.archive.resolve().is_relative_to(args.articles.resolve())):
            parser.error("Use --articles only for adaptive mixing and keep its directory separate")
        if args.article_order=="trigram" and (not args.articles or args.mode!="tokens" or args.use_trace):
            parser.error("Trigram ordering needs a fresh tokens run with --articles")
        if args.fold and (not adaptive or not 15 <= args.variant_memory <= 25):
            parser.error("Use --fold with adaptive coding and 15..25 variant memory bits")
        if args.form_span is not None and not (args.fold and args.mode=="tokens" and
                -4096<=args.form_span<=4096 and 1<=args.form_rate<=100):
            parser.error("Use --form-span in [-4096,4096] with directly folded tokens and --form-rate 1..100")
        if args.form_preview and not (args.fold and args.mode=="tokens"):
            parser.error("Use --form-preview with directly folded tokens")
        if args.form_split and (not 1 <= args.form_split <= 100 or args.form_span!=0):
            parser.error("Use --form-split 1..100 with --form-span 0")
        if args.form_version and not args.form_split:
            parser.error("Set --form-split and --form-span 0 for a two-pass spelling model")
        if (args.order_policy or args.reverse) and not adaptive:
            parser.error("Vocabulary clustering and reversal require direct adaptive coding")
        if args.phrases and (not adaptive or retained or not 1 <= args.phrases <= 8192
                             or args.order_policy not in (None,"cluster") or args.reverse):
            parser.error("Phrase coding needs forward adaptive coding and optional cluster order")
        if args.features and (not (adaptive or args.stream_mix) or
                              not 1 <= args.features <= (127 if args.stream_mix else 1073741823) or args.no_mix):
            parser.error("Use a mixer with features 1..1073741823 (GRU streams support 1..127)")
        if args.features & (1 << 29) and not (args.features & (1 << 28) and args.features & 2097152):
            parser.error("Retrieval requires typed contexts and the local token cache")
        if args.features & (1 << 28) and (args.mode!="tokens" or args.phrases or not args.features & (1 << 27)):
            parser.error("Typed contexts require direct characters and the continuation model")
        if args.mixer!="classic":
            if (not (1<<28)<=args.features<(1<<29) or not args.features & (1<<28)
                    or args.features & (1<<25) or (args.peer_trace and not args.stack_policy)):
                parser.error("Use scored models with typed contexts and without a second learning-rate schedule")
            if args.mixer=="lstm" and args.payload_codec!="context":
                parser.error("The added online LSTM uses the CPU context stream")
        if args.stack_policy:
            if (args.mixer=="classic" or args.stack_policy==args.order_policy or args.direct_symbols<512):
                parser.error("Choose two different vocabulary policies, 512+ symbols and --mixer score or lstm")
            if args.payload_codec=="nncp" and not (args.use_trace and args.peer_trace and args.stack_trace):
                parser.error("GPU bits-back coding requires all three encoder traces")
        if args.stack_trace and (not args.stack_policy or args.payload_codec!="nncp"):
            parser.error("--stack-trace requires --stack-policy and --payload-codec nncp")
        if args.lexical_mlp and not args.stack_policy:
            parser.error("The lexical MLP requires a second vocabulary")
        if args.extra_policy:
            policies=(args.order_policy,args.stack_policy,*args.extra_policy)
            if (not args.stack_policy or args.payload_codec!="context" or len(policies)>8
                    or len(set(policies))!=len(policies)):
                parser.error("Use 3 to 8 distinct vocabulary policies for CPU ensembles")
        if args.features & 16777216 and not args.features & 8388608:
            parser.error("Bilinear learning rate needs the calibration network (8388608)")
        if (args.features & 4194304) and not (args.features & 2097152):
            parser.error("Long recency window needs the local token cache (2097152)")
        if (args.features & 61440) and not (args.features & 2048):
            parser.error("Lexical training options need the lexical network (2048)")
        if (args.features & 917504) and not (args.features & 65536):
            parser.error("Recurrence options need the gated network (65536)")
        if args.payload_codec == "nncp" and args.mode=="tokens" and args.direct_symbols==256:
            parser.error("NNCP requires more than 256 symbols")
        if args.stream_mix and args.stream_mix[0]>29:
            parser.error("The GRU mixer supports at most 29 memory bits")
        if (args.features & 128) and not (args.features & 2):
            parser.error("Suffix interpolation requires the extra context feature (bit 2)")
        if (args.payload_codec == "neural") != bool(args.stream_checkpoint):
            parser.error("Use --payload-codec neural together with --stream-checkpoint")
        if args.stream_checkpoint and (args.device != "cuda" or args.mode not in ("bridge", "prior")):
            parser.error("The causal payload codec requires a CUDA predictor or its frequency control")
        if args.stream_cache and not args.stream_checkpoint:
            parser.error("A causal cache needs a stream checkpoint")
        if args.stream_mix and (not args.stream_checkpoint or args.stream_cache or args.stream_align != 1
                                or not 1 <= args.stream_batch <= 1024):
            parser.error("Use --stream-mix with a GRU and 1 to 1024 lanes, without cache or alignment")
        if args.correction in ("rans","wide") and args.mode != "bridge":
            parser.error("rANS requires a hinted neural model")
        if args.correction=="adaptive" and not (args.mode=="prior" and 8<=args.hint_bits<=13 and
                                              15<=args.quotient_memory<=25 and 1<=args.quotient_rate<=100):
            parser.error("Use --mode prior with 8..13 hint bits, 15..25 memory bits and rate 1..100")
        if args.temperature!=1. and args.correction not in ("rans","wide"):
            parser.error("Use temperature scaling with --correction rans or wide")
        if args.correction == "none" and args.mode not in ("table", "bridge"):
            parser.error("Exact prediction is only applicable to table or neural models")
        if args.mode == "zstd" and args.payload_codec != "zstd":
            parser.error("the raw zstd baseline always uses zstd")
        if args.archive.resolve().is_relative_to(args.source.resolve()):
            parser.error("write the archive outside the source")
        if args.batch < 1:
            parser.error("batch must be positive")
        report = encode(args)
    else:
        if args.samples < 0:
            parser.error("samples must be nonnegative")
        report = decode(args)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
