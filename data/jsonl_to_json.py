# -*- coding: utf-8 -*-
import os, json, argparse
from pathlib import Path

PREFERRED_ORDER = ["instruction", "input", "output"]

def order_and_pad(obj, ensure_keys=None):
    if not ensure_keys:
        return obj
    # 先按给定顺序放置常用键，再拼接其它键，保证顺序稳定
    out = {}
    for k in ensure_keys:
        out[k] = obj.get(k, "")
    for k, v in obj.items():
        if ensure_keys and k in ensure_keys:
            continue
        out[k] = v
    return out

def write_pretty_array_begin(fout):
    fout.write("[\n")

def write_pretty_array_item(fout, obj, is_first):
    # 先把对象序列化为缩进=2的 JSON，再整体缩进两空格以放入数组
    s = json.dumps(obj, ensure_ascii=False, indent=2)
    s = "\n".join("  " + line for line in s.splitlines())
    if not is_first:
        fout.write(",\n")
    fout.write(s)

def write_pretty_array_end(fout):
    fout.write("\n]\n")

def jsonl_to_json_array_pretty(in_path: Path, out_path: Path, ensure_keys=None):
    """把 JSONL 转为漂亮版 JSON 数组（流式写出，避免占满内存）。"""
    if not in_path.exists():
        print(f"[SKIP] {in_path} 不存在")
        return 0
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    with open(in_path, "r", encoding="utf-8") as fin, open(out_path, "w", encoding="utf-8") as fout:
        write_pretty_array_begin(fout)
        first = True
        for line in fin:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception as e:
                print(f"[WARN] {in_path.name} 第{n+1}行解析失败：{e}，已跳过")
                continue
            obj = order_and_pad(obj, ensure_keys=ensure_keys)
            write_pretty_array_item(fout, obj, first)
            first = False
            n += 1
        write_pretty_array_end(fout)
    print(f"[OK] {in_path.name} -> {out_path.name}  共 {n} 条（漂亮版）")
    return n

def merge_two_json_arrays_pretty(a_path: Path, b_path: Path, out_path: Path, ensure_keys=None):
    """把两个 JSON 数组文件合并为一个漂亮版数组。"""
    total = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fout:
        write_pretty_array_begin(fout)
        first = True

        def emit_from(p: Path):
            nonlocal first, total
            if not p.exists():
                return
            with open(p, "r", encoding="utf-8") as f:
                try:
                    arr = json.load(f)
                except Exception as e:
                    print(f"[WARN] 读取 {p} 失败：{e}，已跳过")
                    return
                if not isinstance(arr, list):
                    print(f"[WARN] {p} 不是数组，已跳过")
                    return
                for obj in arr:
                    obj = order_and_pad(obj, ensure_keys=ensure_keys)
                    write_pretty_array_item(fout, obj, first)
                    first = False
                    total += 1

        emit_from(a_path)
        emit_from(b_path)
        write_pretty_array_end(fout)
    print(f"[OK] 合并 -> {out_path.name}  共 {total} 条（漂亮版）")
    return total

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", type=str, default=r"D:\M1_Data_Preparation\data\processed")
    ap.add_argument("--out_dir", type=str, default=r"D:\M1_Data_Preparation\data\processed")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 逐个转换（SFT/DPO/PPO/EVAL）
    jsonl_to_json_array_pretty(in_dir/"sft_train.jsonl", out_dir/"sft_train.json",
                               ensure_keys=PREFERRED_ORDER)
    jsonl_to_json_array_pretty(in_dir/"sft_dev.jsonl", out_dir/"sft_dev.json",
                               ensure_keys=PREFERRED_ORDER)
    jsonl_to_json_array_pretty(in_dir/"dpo.jsonl", out_dir/"dpo.json")
    jsonl_to_json_array_pretty(in_dir/"ppo.jsonl", out_dir/"ppo.json")
    jsonl_to_json_array_pretty(in_dir/"eval_cmb.jsonl", out_dir/"eval_cmb.json")
    jsonl_to_json_array_pretty(in_dir/"eval_cmexam.jsonl", out_dir/"eval_cmexam.json")

    # 额外合并一个总的 SFT 数组
    merge_two_json_arrays_pretty(out_dir/"sft_train.json", out_dir/"sft_dev.json",
                                 out_dir/"sft_all.json", ensure_keys=PREFERRED_ORDER)

if __name__ == "__main__":
    main()
