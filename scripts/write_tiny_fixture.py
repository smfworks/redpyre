#!/usr/bin/env python3
"""Write a tiny GGUF fixture matching crates/redpyre-core/src/fixture.rs."""
import struct
import sys

def align(n, a=32):
    return (n + a - 1) // a * a

def wstr(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b

def kv_str(k, v):
    return wstr(k) + struct.pack("<I", 8) + wstr(v)

def kv_u32(k, v):
    return wstr(k) + struct.pack("<I", 4) + struct.pack("<I", v)

def kv_f32(k, v):
    return wstr(k) + struct.pack("<I", 6) + struct.pack("<f", v)

def kv_bool(k, v):
    return wstr(k) + struct.pack("<I", 7) + struct.pack("<B", 1 if v else 0)

def kv_arr_str(k, items):
    out = wstr(k) + struct.pack("<I", 9) + struct.pack("<I", 8) + struct.pack("<Q", len(items))
    for s in items:
        out += wstr(s)
    return out

def tokens(n):
    out = ["<unk>", "<s>", "</s>"]
    for i in range(3, n):
        ch = chr(i)
        out.append(ch if not ch.isprintable() is False and not ch.isspace() or ch == " " else f"<{i}>")
        if not ch.isprintable():
            out[-1] = f"<{i}>"
        else:
            out[-1] = ch
    return out

def f32s(n, seed):
    state = seed
    data = bytearray()
    for _ in range(n):
        state = (state * 6364136223846793005 + 1) & ((1 << 64) - 1)
        u = ((state >> 33) & 0xFFFFFFFF) / 0xFFFFFFFF
        data += struct.pack("<f", (u * 2.0 - 1.0) * 0.02)
    return bytes(data)

def ones(n):
    return b"".join(struct.pack("<f", 1.0) for _ in range(n))

def main():
    path, kind = sys.argv[1], sys.argv[2]
    moe = kind == "moe"
    n_vocab, n_embd, n_layer, n_head, n_head_kv, n_ff = 128, 16, 2, 4, 2, 32
    n_expert, n_used = (4, 2) if moe else (0, 1)
    arch = "qwen2moe" if moe else "llama"
    hd = n_embd // n_head
    tensors = []

    def add(name, dims, data):
        tensors.append((name, dims, data))

    seed = 0xC0FFEE
    add("token_embd.weight", [n_embd, n_vocab], f32s(n_embd * n_vocab, seed))
    add("output_norm.weight", [n_embd], ones(n_embd))
    add("output.weight", [n_embd, n_vocab], f32s(n_embd * n_vocab, seed + 1))
    for i in range(n_layer):
        add(f"blk.{i}.attn_norm.weight", [n_embd], ones(n_embd))
        add(f"blk.{i}.attn_q.weight", [n_embd, n_head * hd], f32s(n_embd * n_head * hd, seed + 10 + i))
        add(f"blk.{i}.attn_k.weight", [n_embd, n_head_kv * hd], f32s(n_embd * n_head_kv * hd, seed + 20 + i))
        add(f"blk.{i}.attn_v.weight", [n_embd, n_head_kv * hd], f32s(n_embd * n_head_kv * hd, seed + 30 + i))
        add(f"blk.{i}.attn_output.weight", [n_head * hd, n_embd], f32s(n_head * hd * n_embd, seed + 40 + i))
        add(f"blk.{i}.ffn_norm.weight", [n_embd], ones(n_embd))
        if not moe:
            add(f"blk.{i}.ffn_gate.weight", [n_embd, n_ff], f32s(n_embd * n_ff, seed + 50 + i))
            add(f"blk.{i}.ffn_up.weight", [n_embd, n_ff], f32s(n_embd * n_ff, seed + 60 + i))
            add(f"blk.{i}.ffn_down.weight", [n_ff, n_embd], f32s(n_ff * n_embd, seed + 70 + i))
        else:
            add(f"blk.{i}.ffn_gate_inp.weight", [n_embd, n_expert], f32s(n_embd * n_expert, seed + 80 + i))
            for e in range(n_expert):
                add(f"blk.{i}.ffn_gate.{e}.weight", [n_embd, n_ff], f32s(n_embd * n_ff, seed + 90 + e))
                add(f"blk.{i}.ffn_up.{e}.weight", [n_embd, n_ff], f32s(n_embd * n_ff, seed + 100 + e))
                add(f"blk.{i}.ffn_down.{e}.weight", [n_ff, n_embd], f32s(n_ff * n_embd, seed + 110 + e))

    kvs = [
        kv_str("general.architecture", arch),
        kv_u32("general.alignment", 32),
        kv_u32(f"{arch}.embedding_length", n_embd),
        kv_u32(f"{arch}.block_count", n_layer),
        kv_u32(f"{arch}.attention.head_count", n_head),
        kv_u32(f"{arch}.attention.head_count_kv", n_head_kv),
        kv_u32(f"{arch}.feed_forward_length", n_ff),
        kv_u32(f"{arch}.context_length", 128),
        kv_f32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5),
        kv_f32(f"{arch}.rope.freq_base", 10000.0),
        kv_str("tokenizer.ggml.model", "redpyre-fixture"),
        kv_arr_str("tokenizer.ggml.tokens", tokens(n_vocab)),
        kv_u32("tokenizer.ggml.bos_token_id", 1),
        kv_u32("tokenizer.ggml.eos_token_id", 2),
        kv_bool("tokenizer.ggml.add_bos_token", True),
    ]
    if moe:
        kvs += [
            kv_u32(f"{arch}.expert_count", n_expert),
            kv_u32(f"{arch}.expert_used_count", n_used),
        ]
    meta = b"".join(kvs)
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs))
    offset = 0
    infos = b""
    payloads = []
    for name, dims, data in tensors:
        offset = align(offset)
        infos += wstr(name) + struct.pack("<I", len(dims))
        for d in dims:
            infos += struct.pack("<Q", d)
        infos += struct.pack("<I", 0) + struct.pack("<Q", offset)
        payloads.append((offset, data))
        offset += len(data)
    blob = header + meta + infos
    data_start = align(len(blob))
    out = bytearray(blob + b"\x00" * (data_start - len(blob)))
    for off, data in payloads:
        abs_off = data_start + off
        if len(out) < abs_off:
            out.extend(b"\x00" * (abs_off - len(out)))
        out.extend(data)
    open(path, "wb").write(out)

if __name__ == "__main__":
    main()
