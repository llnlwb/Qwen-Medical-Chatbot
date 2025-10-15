import argparse, json, re, os
from pathlib import Path
from typing import List, Tuple, Dict, Any

PREFERRED_READ_ENCODINGS = ["utf-8", "utf-8-sig", "gbk"]

def read_text_with_fallback(path: Path) -> str:
    last_err = None
    for enc in PREFERRED_READ_ENCODINGS:
        try:
            return path.read_text(encoding=enc)
        except Exception as e:
            last_err = e
    raise last_err

def load_records(path: Path) -> List[Dict[str, Any]]:
    """
    支持两种输入：
    1) 纯 JSON（数组/对象）
    2) JSONL（按行一个JSON）
    """
    text = read_text_with_fallback(path).strip()

    # 先尝试整体 JSON
    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            return obj
        elif isinstance(obj, dict):
            return [obj]
    except Exception:
        pass

    # 回退为 JSONL
    records = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                records.append(json.loads(s))
            except Exception:
                # 忽略无效行
                continue
    return records

def clean_instruction(s: str) -> str:
    s = s.strip()
    s = re.sub(r'答案[:：]\s*$', '', s)        # 去掉尾部“答案：”
    s = re.sub(r'\s+', ' ', s)                 # 合并空白
    return s

def extract_pairs_from_record(rec: Dict[str, Any]) -> List[Tuple[str, str]]:
    """
    兼容三种常见结构：
    A) {"conversations":[{"from":"human","value":...},{"from":"gpt","value":...}, ...]}
    B) {"messages":[{"role":"user","content":...},{"role":"assistant","content":...}, ...]}
    C) {"prompt": "...", "response": "..."}
    """
    pairs: List[Tuple[str, str]] = []

    # A) conversations
    convs = rec.get("conversations")
    if isinstance(convs, list):
        pending_human = None
        for turn in convs:
            role = turn.get("from")
            val = (turn.get("value") or "").strip()
            if role in ("human", "user"):
                pending_human = val
            elif role in ("gpt", "assistant") and pending_human is not None:
                pairs.append((pending_human, val))
                pending_human = None
        return pairs

    # B) messages
    msgs = rec.get("messages")
    if isinstance(msgs, list):
        pending_user = None
        for m in msgs:
            role = m.get("role")
            content = (m.get("content") or "").strip()
            if role in ("user", "human"):
                pending_user = content
            elif role in ("assistant", "gpt") and pending_user is not None:
                pairs.append((pending_user, content))
                pending_user = None
        return pairs

    # C) prompt/response
    if "prompt" in rec and "response" in rec:
        return [((rec.get("prompt") or "").strip(), (rec.get("response") or "").strip())]

    return pairs

def convert(src: Path) -> List[Dict[str, Any]]:
    records = load_records(src)
    out = []
    for rec in records:
        for instr, ans in extract_pairs_from_record(rec):
            instr = clean_instruction(instr)
            ans = ans.strip()
            if instr and ans:
                out.append({
                    "instruction": instr,
                    "input": "",
                    "output": ans
                })
    return out

def main():
    parser = argparse.ArgumentParser(description="TCMChat -> LLaMA-Factory SFT 格式转换")
    parser.add_argument("--src", required=True, help="源数据路径（JSON 或 JSONL）")
    parser.add_argument("--dst", required=True, help="输出 JSON 路径")
    parser.add_argument("--indent", type=int, default=2, help="输出缩进，设为0可压缩")
    parser.add_argument("--ensure_ascii", action="store_true", help="启用 ASCII 转义（默认关闭以保留中文）")
    args = parser.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)

    if not src.exists():
        raise FileNotFoundError(f"源文件不存在：{src}")

    dst.parent.mkdir(parents=True, exist_ok=True)

    data = convert(src)
    with dst.open("w", encoding="utf-8") as f:
        if args.indent > 0:
            json.dump(data, f, ensure_ascii=args.ensure_ascii, indent=args.indent)
        else:
            json.dump(data, f, ensure_ascii=args.ensure_ascii, separators=(",", ":"))

    print(f"[OK] 转换完成：输入 {len(load_records(src))} 条记录 -> 输出 {len(data)} 条样本")
    print(f"[OUT] {dst}")

if __name__ == "__main__":
    main()
