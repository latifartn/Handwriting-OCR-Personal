"""Single Ollama-based PDF to plain-text OCR pipeline."""
import argparse, base64, io, json, time, urllib.request, urllib.error
from pathlib import Path
from datetime import datetime
import cv2, numpy as np
from PIL import Image
try:
    import pymupdf
except ImportError:
    import fitz as pymupdf

CTX = 8192

def pdf_pages(path, dpi):
    doc = pymupdf.open(str(path))
    pages = []
    try:
        for page in doc:
            pix = page.get_pixmap(matrix=pymupdf.Matrix(dpi/72, dpi/72), alpha=False)
            arr = np.frombuffer(pix.samples, dtype=np.uint8)
            if pix.n == 1:
                arr = cv2.cvtColor(arr.reshape(pix.height, pix.width), cv2.COLOR_GRAY2RGB)
            elif pix.n == 3:
                arr = arr.reshape(pix.height, pix.width, 3)
            elif pix.n == 4:
                arr = cv2.cvtColor(arr.reshape(pix.height, pix.width, 4), cv2.COLOR_RGBA2RGB)
            else:
                raise ValueError("Unsupported PDF image format")
            pages.append(np.ascontiguousarray(arr))
    finally:
        doc.close()
    return pages

def blank(img):
    return float(np.mean(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) > 245)) > .995

def encode(img, limit):
    h, w = img.shape[:2]
    scale = min(1.0, limit / max(h, w))
    if scale < 1:
        img = cv2.resize(img, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()

def ollama(messages, args, temperature=0, extra=None):
    opts = {"temperature": temperature, "num_ctx": CTX}
    if extra:
        opts.update(extra)
    body = json.dumps({"model":args.model,"messages":messages,"stream":False,"options":opts}).encode()
    req = urllib.request.Request(args.url.rstrip("/")+"/api/chat", data=body,
        headers={"Content-Type":"application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=args.timeout) as r:
            return json.loads(r.read().decode()).get("message",{}).get("content","")
    except urllib.error.HTTPError as e:
        raise RuntimeError("Ollama HTTP "+str(e.code)+": "+e.read().decode(errors="replace")) from None
    except urllib.error.URLError as e:
        raise RuntimeError("Cannot reach Ollama: "+str(e.reason)) from None

def check_model(args):
    req = urllib.request.Request(args.url.rstrip("/")+"/api/tags")
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            names = [m.get("name","") for m in json.loads(r.read().decode()).get("models",[])]
    except Exception as e:
        raise SystemExit("Cannot connect to Ollama: "+str(e))
    if args.model not in names and args.model+":latest" not in names:
        raise SystemExit("Model missing. Run: ollama pull "+args.model)

PROMPT = """Transcribe only text visible in this image. Read top to bottom and left to right.
Preserve spelling, numbers, dates, punctuation, names, handwritten and printed text.
Do not infer, summarize, extract fields, or guess. Use [?] for unreadable text.
Use [x] for marked checkboxes and [ ] for empty ones. Output only plain text."""

def tidy(text):
    text = str(text or "").replace("\r\n","\n").replace("\r","\n")
    text = text.replace("\u00a0"," ").replace("\u200b","")
    lines, prev, repeats = [], None, 0
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("```"):
            if lines and lines[-1] != "": lines.append("")
            prev, repeats = None, 0
            continue
        if line == prev:
            repeats += 1
            if repeats >= 2: continue
        else:
            prev, repeats = line, 0
        lines.append(line)
    while lines and lines[-1] == "": lines.pop()
    return "\n".join(lines)

def transcribe(pages, args, stem):
    out = []
    debug = Path(args.debug) if args.debug else None
    if debug: debug.mkdir(parents=True, exist_ok=True)
    for n, page in enumerate(pages, 1):
        if blank(page):
            out.append("")
            continue
        if debug: Image.fromarray(page).save(debug/(stem+"_p"+str(n)+".png"))
        msg = [{"role":"system","content":PROMPT},
               {"role":"user","content":"Transcribe this page exactly.","images":[encode(page,args.max_side)]}]
        result, error = "", None
        for temp, extra in [(0,None),(.3,{"repeat_penalty":1.15,"num_predict":3000})]:
            try:
                result = tidy(ollama(msg,args,temp,extra))
                if result: break
            except RuntimeError as e:
                error = e
        if not result and error: result = "[transcription failed: "+str(error)[:150]+"]"
        if debug: (debug/(stem+"_p"+str(n)+".txt")).write_text(result,encoding="utf-8")
        out.append(result)
        print("    page",n,"/",len(pages),"done")
    return out

def main():
    p = argparse.ArgumentParser(description="Local Ollama PDF handwriting OCR to .txt")
    p.add_argument("input")
    p.add_argument("--out-dir",default="out")
    p.add_argument("--debug",default="")
    p.add_argument("--dpi",type=int,default=300)
    p.add_argument("--model",default="qwen2.5vl:7b")
    p.add_argument("--max-side",type=int,default=2800)
    p.add_argument("--url",default="http://localhost:11434")
    p.add_argument("--timeout",type=int,default=900)
    p.add_argument("--num-ctx",type=int,default=8192)
    p.add_argument("--plain",action="store_true")
    p.add_argument("--combine",action="store_true")
    a = p.parse_args()
    if min(a.dpi,a.max_side,a.timeout,a.num_ctx) <= 0: p.error("numeric options must be positive")
    global CTX
    CTX = a.num_ctx
    path = Path(a.input)
    pdfs = [path] if path.is_file() and path.suffix.lower()==".pdf" else sorted(path.glob("*.pdf")) if path.is_dir() else []
    if not pdfs:
        print("No PDF files found:",a.input)
        return
    check_model(a)
    target = Path(a.out_dir)
    target.mkdir(parents=True,exist_ok=True)
    combined, ok, failed = [], 0, 0
    for i,pdf in enumerate(pdfs,1):
        print("["+str(i)+"/"+str(len(pdfs))+"]",pdf.name)
        start = time.perf_counter()
        try:
            pages = pdf_pages(pdf,a.dpi)
            texts = transcribe(pages,a,pdf.stem)
            if a.plain:
                content = "\n\n".join(t or "[no text found on this page]" for t in texts).strip()+"\n"
            else:
                parts = ["HANDWRITING TRANSCRIPT","Source: "+pdf.name,"Pages: "+str(len(pages)),
                         "Created: "+datetime.now().strftime("%Y-%m-%d %H:%M"),"="*64,""]
                for n,t in enumerate(texts,1):
                    parts += ["--- Page "+str(n)+" of "+str(len(pages))+" ---","",t or "[no text found on this page]",""]
                content = "\n".join(parts).rstrip()+"\n"
            dest = target/(pdf.stem+".txt")
            dest.write_text(content,encoding="utf-8-sig")
            combined.append(content)
            print(" ->",dest,"|",round(time.perf_counter()-start,1),"s")
            ok += 1
        except Exception as e:
            print(" FAILED:",e)
            failed += 1
    if a.combine and combined:
        (target/"ALL_TRANSCRIPTS.txt").write_text("\n\n"+"#"*64+"\n\n".join(combined),encoding="utf-8-sig")
    print("[done]",ok,"succeeded,",failed,"failed")

if __name__ == "__main__":
    main()
