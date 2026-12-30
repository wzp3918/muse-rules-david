#!/usr/bin/env python3
"""人员花名册 vs 证件页核对（本地 OCR，不外发）。

用法:
  python3 personnel_check.py 花名册.pdf [--roster-pages 1-10] [--cred-pages 11-313]
                             [--out 结果.json] [--dpi 110] [--scale 0.5]

流程:
  1. 花名册表走 PDF 文本层提取 序号/姓名/身份证号/出生日期/年龄/保安员证号
  2. 证件页渲染后用 RapidOCR 本地识别，抓 18 位身份证号并验校验码
  3. 自动匹配，输出: 一致 / 表有证无 / 证有表无 / 姓名不一致 / 无法识别页
异常项仍须人工逐页看图定版；一致项随机抽查。
"""
import argparse, json, re, subprocess, sys, tempfile, os
from pathlib import Path

ID_RE = re.compile(r"\d{17}[\dXx]")
W = [7,9,10,5,8,4,2,1,6,3,7,9,10,5,8,4,2]
CHK = "10X98765432"

def id_ok(s):
    return len(s) == 18 and CHK[sum(int(s[i])*W[i] for i in range(17)) % 11] == s[17].upper()

def parse_range(s, total):
    a, b = s.split("-"); return int(a), min(int(b), total)

def pdf_pages(pdf):
    out = subprocess.check_output(["pdfinfo", pdf], text=True)
    return int(re.search(r"Pages:\s+(\d+)", out).group(1))

def parse_roster(pdf, a, b):
    txt = subprocess.check_output(
        ["pdftotext", "-raw", "-f", str(a), "-l", str(b), pdf, "-"], text=True)
    txt = txt.replace("\f", "\n")
    # 记录形如: 序号 \n 姓名逐字 \n 身份证号(17位+1位) \n 出生日期 \n 年龄 \n 已持证 \n 京 证号
    pat = re.compile(
        r"(?m)^(\d{1,3})\s*\n((?:[^\d\s]\s*\n){2,4})(\d{17})\s*\n([\dXx])\s*\n"
        r"(\d{4}-\d{2}-\d)\s*\n(\d)\s*\n(\d{1,3})\s*\n已持\s*\n证\s*\n京\s*([^\d\s]?\s*\n\s*[0-9]{8,}|[0-9]{8,})")
    people = []
    for m in pat.finditer(txt):
        seq, name_raw, id17, idlast, birth_a, birth_b, age, cert = m.groups()
        people.append({
            "seq": int(seq),
            "name": re.sub(r"\s+", "", name_raw),
            "id": id17 + idlast.upper(),
            "birth_roster": birth_a + birth_b,
            "age_roster": int(age),
            "cert_roster": "京" + re.sub(r"\s+", "", cert),
        })
    people.sort(key=lambda p: p["seq"])
    return people

def extract_ids(text, roster_ids=None):
    """从 OCR 文本抓身份证号: 数字串滑动窗口 + 校验码过滤 (防多读一位)。
    多个窗口都过校验时优先取花名册里有的那个 (防误报表外人员)。"""
    found = []
    for run in re.findall(r"[0-9Xx]{15,}", re.sub(r"\s+", "", text)):
        for i in range(len(run) - 17):
            cand = run[i:i+18].upper()
            if id_ok(cand) and cand not in found:
                found.append(cand)
    if roster_ids:
        hit = [c for c in found if c in roster_ids]
        if hit:
            return hit
    return found

def extract_validity(text):
    """身份证有效期限 -> (起, 止) ISO日期; 长期返回 (起, '长期'); 无返回 None。"""
    t = re.sub(r"\s+", "", text)
    m = re.search(r"有效期限(\d{4})\.(\d{2})\.(\d{2})-(\d{4})\.(\d{2})\.(\d{2})", t)
    if m:
        g = m.groups()
        return f"{g[0]}-{g[1]}-{g[2]}", f"{g[3]}-{g[4]}-{g[5]}"
    m = re.search(r"有效期限(\d{4})\.(\d{2})\.(\d{2})-长期", t)
    if m:
        g = m.groups()
        return f"{g[0]}-{g[1]}-{g[2]}", "长期"
    return None

def extract_cert_no(text):
    """保安员证号: 京+数字 (含京大/京丰/京顺等前缀)。"""
    t = re.sub(r"\s+", "", text)
    m = re.search(r"证件编号[:：]?(京[^0-9\s]?\d{8,})", t)
    if m:
        return m.group(1)
    m = re.search(r"(京[^0-9\s]?\d{10,})", t)
    return m.group(1) if m else None

def extract_gender(text):
    m = re.search(r"性别\s*([男女])", text)
    return m.group(1) if m else None

def ocr_credentials(pdf, a, b, dpi, scale, roster_ids=None):
    """优先抽 PDF 内嵌图片识别 (快); 无内嵌图才渲染。找到有效身份证号即跳过同页其余图。"""
    import io
    import numpy as np
    from PIL import Image
    from pypdf import PdfReader
    from rapidocr_onnxruntime import RapidOCR
    eng = RapidOCR()
    reader = PdfReader(pdf)
    pages = {}
    for pageno in range(a, b + 1):
        texts, ids = [], []
        images = list(reader.pages[pageno - 1].images)
        if images:
            for im in images:
                img = Image.open(io.BytesIO(im.data)).convert("RGB")
                if img.width > 640:
                    img = img.resize((640, int(img.height * 640 / img.width)))
                res, _ = eng(np.array(img))
                texts.append(" ".join(x[1] for x in res) if res else "")
                ids = extract_ids(" ".join(texts), roster_ids)
        else:
            with tempfile.TemporaryDirectory() as td:
                subprocess.check_call(
                    ["pdftoppm", "-png", "-r", str(dpi), "-f", str(pageno),
                     "-l", str(pageno), pdf, os.path.join(td, "p")],
                    stdout=subprocess.DEVNULL)
                f = next(Path(td).glob("p-*.png"))
                res, _ = eng(str(f))
                texts.append(" ".join(x[1] for x in res) if res else "")
                ids = extract_ids(texts[0], roster_ids)
        text = " ".join(texts)
        pages[pageno] = {"ids": ids, "ids_valid": ids, "text": text,
                         "validity": extract_validity(text),
                         "cert_no": extract_cert_no(text),
                         "gender": extract_gender(text)}
        if pageno % 25 == 0 or pageno == b:
            print(f"OCR {pageno}/{b}", file=sys.stderr)
    return pages

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--roster-pages", default="1-10")
    ap.add_argument("--cred-pages", default=None, help="默认 花名册后一页-末页")
    ap.add_argument("--out", default="personnel_check_result.json")
    ap.add_argument("--dpi", type=int, default=110)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--service-year", type=int, default=None,
                    help="服务期年份, 如2027: 标出该年内到期的身份证")
    args = ap.parse_args()

    total = pdf_pages(args.pdf)
    ra, rb = parse_range(args.roster_pages, total)
    ca, cb = parse_range(args.cred_pages, total) if args.cred_pages else (rb+1, total)

    roster = parse_roster(args.pdf, ra, rb)
    print(f"花名册提取 {len(roster)} 人 (序号 {roster[0]['seq']}-{roster[-1]['seq']})"
          if roster else "花名册提取 0 人，检查页码范围", file=sys.stderr)
    roster_ids = {p["id"]: p for p in roster}

    pages = ocr_credentials(args.pdf, ca, cb, args.dpi, args.scale, set(roster_ids))

    cred = {}          # id -> [pages]
    unreadable = []    # 无有效身份证号的页
    for pageno, info in sorted(pages.items()):
        if not info["ids_valid"]:
            unreadable.append(pageno)
        for i in info["ids_valid"]:
            cred.setdefault(i, []).append(pageno)

    matched, missing, extra, name_mismatch = [], [], [], []
    for p in roster:
        if p["id"] in cred:
            matched.append({**p, "cred_pages": cred[p["id"]]})
            # 姓名粗查: 证件页 OCR 文本里找不到姓名 -> 标人工看图 (生僻字/跨页断字常见)
            if not any(p["name"] in pages[pg]["text"].replace(" ", "")
                       for pg in cred[p["id"]]):
                name_mismatch.append({"seq": p["seq"], "name": p["name"],
                                      "cred_pages": cred[p["id"]],
                                      "note": "OCR文本未见姓名，人工看图确认"})
        else:
            missing.append(p)
    for i, pgs in sorted(cred.items(), key=lambda kv: kv[1][0]):
        if i not in roster_ids:
            extra.append({"id_last4": i[-4:], "cred_pages": pgs,
                          "ocr_text_head": pages[pgs[0]]["text"][:80]})

    # 有效期 / 保安员证实号 / 性别 / 年龄 逐人汇总
    for p in matched:
        validity = cert_actual = gender_ocr = None
        for pg in p["cred_pages"]:
            info = pages[pg]
            validity = validity or info.get("validity")
            cert_actual = cert_actual or info.get("cert_no")
            gender_ocr = gender_ocr or info.get("gender")
        p["validity"] = validity
        p["cert_actual"] = cert_actual
        p["cert_match"] = (cert_actual == p["cert_roster"]) if cert_actual else None
        p["gender_id"] = "男" if int(p["id"][16]) % 2 else "女"
        p["gender_ocr"] = gender_ocr
        p["age_by_id"] = 2026 - int(p["id"][6:10])
    expiry = []
    if args.service_year:
        for p in matched:
            if p["validity"] and p["validity"][1] != "长期":
                end = p["validity"][1]
                if end < f"{args.service_year}-01-01":
                    expiry.append({"seq": p["seq"], "name": p["name"],
                                   "issue": f"身份证已过期 {end}"})
                elif end <= f"{args.service_year}-12-31":
                    expiry.append({"seq": p["seq"], "name": p["name"],
                                   "issue": f"身份证{args.service_year}年内到期 {end}"})
    cert_mismatch = [{"seq": p["seq"], "name": p["name"],
                      "cert_roster": p["cert_roster"], "cert_actual": p["cert_actual"]}
                     for p in matched if p["cert_match"] is False]
    cert_unread = [{"seq": p["seq"], "name": p["name"]}
                   for p in matched if p["cert_actual"] is None]
    validity_unread = [{"seq": p["seq"], "name": p["name"]}
                       for p in matched if p["validity"] is None]

    # 花名册内部问题: 校验码/出生段/年龄/证号重复
    internal = []
    cert_seen = {}
    for p in roster:
        if not id_ok(p["id"]):
            internal.append({"seq": p["seq"], "name": p["name"], "issue": "身份证号校验码不对"})
        birth_id = f"{p['id'][6:10]}-{p['id'][10:12]}-{p['id'][12:14]}"
        if birth_id != p["birth_roster"]:
            internal.append({"seq": p["seq"], "name": p["name"],
                             "issue": f"出生日期表填{p['birth_roster']}，身份证号段{birth_id}"})
        age_id = 2026 - int(p["id"][6:10])
        if age_id != p["age_roster"]:
            internal.append({"seq": p["seq"], "name": p["name"],
                             "issue": f"年龄表填{p['age_roster']}，按身份证号应{age_id}"})
        cert_seen.setdefault(p["cert_roster"], []).append(p["seq"])
    for cert, seqs in cert_seen.items():
        if len(seqs) > 1:
            internal.append({"issue": f"保安员证号重复 {cert} 序号{seqs}"})

    result = {
        "pdf": args.pdf, "total_pages": total,
        "roster_count": len(roster),
        "matched_count": len(matched),
        "missing_in_credentials": [{"seq": p["seq"], "name": p["name"],
                                    "id_last4": p["id"][-4:]} for p in missing],
        "extra_in_credentials": extra,
        "name_check_manual": name_mismatch,
        "unreadable_pages": unreadable,
        "roster_internal_issues": internal,
        "expiry_issues": expiry,
        "cert_mismatch": cert_mismatch,
        "cert_unread": cert_unread,
        "validity_unread": validity_unread,
        "matched": [{"seq": p["seq"], "name": p["name"], "cred_pages": p["cred_pages"],
                     "validity": p["validity"], "cert_roster": p["cert_roster"],
                     "cert_actual": p["cert_actual"], "cert_match": p["cert_match"],
                     "gender_id": p["gender_id"], "gender_ocr": p["gender_ocr"],
                     "age_roster": p["age_roster"], "age_by_id": p["age_by_id"]}
                    for p in matched],
    }
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(f"一致 {len(matched)} | 表有证无 {len(missing)} "
          f"{[(p['seq'],p['name']) for p in missing]} | "
          f"证有表无 {len(extra)} {[(e['id_last4'],e['cred_pages']) for e in extra]} | "
          f"姓名待人工 {len(name_mismatch)} | 无法识别页 {unreadable} | "
          f"表内问题 {len(internal)} | 证号不一致 {len(cert_mismatch)} | "
          f"证号未读到 {len(cert_unread)} | 有效期未读到 {len(validity_unread)} | "
          f"到期问题 {len(expiry)}")
    print(f"结果: {args.out}")

if __name__ == "__main__":
    main()
