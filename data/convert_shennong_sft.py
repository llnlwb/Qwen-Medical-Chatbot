import json, os, re
from pathlib import Path
from typing import Dict, Any, Iterable, List, Tuple
from datasets import load_dataset, DatasetDict, Dataset

OUT_DIR = Path(r"D:\M1_Data_Preparation\data")
OUT_PATH = OUT_DIR / "shenong_tcm_sft.json"

def clean_text(s: str) -> str:
    s = (s or "").strip()
    # 去掉尾部“答案：”提示与多余空白
    s = re.sub(r'(答案[:：]\s*)+$', '', s)
    s = re.sub(r'\s+', ' ', s)
    return s

def from_messages(x: Dict[str, Any]) -> List[Tuple[str, str]]:
    pairs = []
    msgs = x.get("messages")
    if isinstance(msgs, list):
        pending = None
        for m in msgs:
            role = m.get("role")
            content = (m.get("content") or "").strip()
            if role in ("user","human"):
                pending = content
            elif role in ("assistant","gpt") and pending:
                pairs.append((pending, content))
                pending = None
    convs = x.get("conversations")
    if isinstance(convs, list):
        pending = None
        for t in convs:
            role = t.get("from") or t.get("role")
            content = (t.get("value") or t.get("content") or "").strip()
            if role in ("user","human"):
                pending = content
            elif role in ("assistant","gpt") and pending:
                pairs.append((pending, content))
                pending = None
    return pairs

def pick_pair(x: Dict[str, Any]) -> List[Tuple[str, str]]:
    # 1) 直接成对字段
    for a,b in [
        ("instruction","output"),
        ("question","answer"),
        ("query","response"),
        ("prompt","completion"),
        ("prompt","response"),
        ("input","output"),
    ]:
        if (a in x) and (b in x) and x[a] and x[b]:
            return [(str(x[a]), str(x[b]))]
    # 2) role 对话
    pairs = from_messages(x)
    if pairs:
        return pairs
    # 3) 保险兜底：如果有 'title' + 'answer'/'content'
    if "title" in x and ("answer" in x or "content" in x):
        ans = x.get("answer") or x.get("content")
        if ans:
            return [(str(x["title"]), str(ans))]
    return []

def iter_all_examples(ds: DatasetDict | Dataset) -> Iterable[Dict[str, Any]]:
    if isinstance(ds, DatasetDict):
        for split_name, d in ds.items():
            for ex in d:
                yield ex
    else:
        for ex in ds:
            yield ex

def main():
    print("[INFO] Loading dataset: michaelwzhu/ShenNong_TCM_Dataset")
    ds = load_dataset("michaelwzhu/ShenNong_TCM_Dataset")  # 自动下载并缓存

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = []
    n_in = 0
    for ex in iter_all_examples(ds):
        n_in += 1
        for ins, ans in pick_pair(ex):
            ins = clean_text(ins)
            ans = clean_text(ans)
            if ins and ans:
                out.append({"instruction": ins, "input": "", "output": ans})

    with OUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"[OK] 输入记录: {n_in} → 导出样本: {len(out)}")
    print(f"[OUT] {OUT_PATH}")

if __name__ == "__main__":
    main()

