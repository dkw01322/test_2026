"""정답이 접힌 단일 HTML 학습 자료 만들기. 선택 의존성: pip install Markdown.

실행: python -m examples.build_study_html
기본 학습/테스트에는 Markdown 패키지가 필요하지 않다.
"""
from pathlib import Path
import html
import re
import markdown
from markdown.extensions.toc import slugify_unicode

ROOT = Path(__file__).resolve().parents[1]
DOCS = [
    ("overview", "시작·실행 명령", "README.md"),
    ("coverage", "논문 10편 · 실습 50요소", "PRACTICAL_INDEX.md"),
    ("adaptation", "조건 변경·진단 대응표", "docs/practice_adaptation.md"),
    ("mock", "120분 · 2문제 연습", "docs/practice_120min.md"),
    ("drills", "오류 8개·핵심 변형", "docs/practice_core_variants.md"),
    ("yolo", "YOLO 오류 수정·전체 구현", "docs/yolo_debug.md"),
    ("clip", "CLIP 전체 구현", "docs/clip_guide.md"),
    ("vit_swin", "ViT·Swin-Unet", "docs/vit_swin.md"),
    ("pointnet", "PointNet 분류·분할", "docs/practice_pointnet.md"),
    ("bev", "BEV 투영·시간 정렬", "docs/practice_bevformer.md"),
    ("depth", "Depth · 교사/학생", "docs/practice_depth.md"),
    ("vggt", "VGGT · 다중 시점 기하", "docs/practice_vggt.md"),
    ("vlm", "VLM 연결부·Qwen 방식", "docs/vlm_bridge.md"),
    ("vlm_ops", "영상·KL/router·RL 부품", "docs/practice_vlm_variants.md"),
    ("provided", "제공 백본 연결", "docs/provided_backbones.md"),
    ("intern_vla", "InternVL 방식·VLA", "docs/internvl_vla.md"),
    ("validation", "실행 확인 결과", "VALIDATION.md"),
    ("practical", "이전 공통 규약", "docs/05_practical_map.md"),
    ("concepts", "1·2교시 개념 요약", "docs/01_concepts.md"),
    ("period1", "1교시 · 20문제", "docs/02_period1_questions.md"),
    ("period2", "2교시 · 8문제", "docs/03_period2_questions.md"),
    ("pseudocode", "YOLO·CLIP 의사코드", "docs/04_pseudocode.md"),
]

CSS = """
:root{--ink:#192b40;--muted:#53657a;--line:#d8e2ee;--accent:#125aa3;--paper:#fff;--bg:#f1f5f9}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:22px}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.8 system-ui,-apple-system,'Malgun Gothic',sans-serif}
a{color:var(--accent);text-underline-offset:3px}header{padding:44px 28px 32px;background:#172e49;color:#fff}
header .wrap{max-width:1280px;margin:auto}header h1{font-size:32px;margin:0 0 10px;line-height:1.4}
header p{max-width:820px;color:#d6e4f4;margin:8px 0}.tag{font-size:13px;letter-spacing:.08em;color:#b5d9ff}
.layout{max-width:1340px;margin:auto;display:grid;grid-template-columns:235px minmax(0,1fr);gap:26px;padding:28px}
nav{position:sticky;top:18px;align-self:start;max-height:95vh;overflow:auto;font-size:14px}
nav a{display:block;padding:7px 10px;text-decoration:none;border-left:3px solid transparent}
nav a:hover{background:#e2edf8;border-color:var(--accent)}nav strong{display:block;padding:10px}
main{min-width:0}section{background:var(--paper);padding:30px 34px;margin:0 0 24px;border:1px solid var(--line);border-radius:14px}
h1{font-size:27px;line-height:1.45;margin-top:0}h2{font-size:22px;line-height:1.55;margin:36px 0 14px;border-top:1px solid var(--line);padding-top:26px}
h3{font-size:18px;margin:26px 0 10px}p{margin:12px 0}li{margin:6px 0}ul,ol{padding-left:26px}
table{display:block;overflow-x:auto;border-collapse:collapse;font-size:14px;margin:18px 0;width:100%}
th,td{border:1px solid var(--line);text-align:left;padding:10px 12px;vertical-align:top;min-width:110px}th{background:#edf3f9}
pre{background:#102237;color:#e4f1ff;padding:18px 20px;border-radius:9px;overflow:auto;font:13px/1.7 ui-monospace,Consolas,monospace}
code{font-family:ui-monospace,Consolas,monospace;font-size:.9em;background:#edf2f8;padding:2px 4px;border-radius:3px}
pre code{background:none;padding:0;font-size:inherit}blockquote{margin:16px 0;padding:5px 18px;border-left:4px solid #73a4d5;background:#f1f7ff}
details{border:1px solid #b8cee5;border-radius:9px;margin:18px 0;background:#f7fbff}
summary{cursor:pointer;font-weight:650;padding:12px 16px;color:#164c80}details[open]{padding:0 16px 12px}
details[open]>summary{margin:0 -16px 8px;border-bottom:1px solid #d4e2f0}details p{margin:10px 0}
.options{list-style:none;padding:0}.options label{display:flex;gap:11px;align-items:flex-start;padding:10px 14px;border:1px solid var(--line);border-radius:7px;cursor:pointer;background:#fff}
.options input{margin-top:7px;accent-color:#125aa3;flex-shrink:0}.options label:has(input:checked){background:#eaf3ff;border-color:#3b7ec1}
.fill-answer{width:100%;max-width:420px;padding:11px 14px;font:inherit;border:1px solid #b8cee5;border-radius:7px}
.note{background:#eaf3ff;border-left:4px solid #3b7ec1;padding:13px 18px;margin:18px 0}
.toolbar{display:flex;gap:9px;flex-wrap:wrap;margin:18px 0 0}button{font:inherit;font-size:14px;cursor:pointer;background:#fff;color:#1b3d62;border:1px solid #b2cbe5;border-radius:6px;padding:8px 12px}
.code-file summary{font-family:ui-monospace,Consolas,monospace}footer{text-align:center;color:var(--muted);padding:20px;font-size:13px}
@media(max-width:850px){.layout{display:block;padding:14px}nav{position:static;max-height:none;display:flex;flex-wrap:wrap;margin-bottom:16px}nav strong{width:100%}nav a{padding:5px 9px}section{padding:23px 18px}header{padding:30px 20px}header h1{font-size:26px}h1{font-size:23px}h2{font-size:20px}}
@media print{nav,.toolbar{display:none}.layout{display:block;padding:0}body{background:#fff;font-size:11pt}header{background:#fff;color:#000;padding:0 15px}header p,.tag{color:#333}section{border:none;padding:12px 15px;break-before:page}pre{white-space:pre-wrap;background:#f5f5f5;color:#111;font-size:9pt}table{font-size:9pt}.code-file{display:none}a{color:#222}}
"""


def render_document(path, key):
    text = path.read_text(encoding="utf-8")
    # GitHub의 details 문법을 Python-Markdown에서도 내부까지 렌더링한다.
    text = text.replace("<details>", '<details markdown="1">')
    converter = markdown.Markdown(extensions=["tables", "fenced_code", "md_in_html", "toc"],
        extension_configs={"toc": {"slugify": lambda value, sep: key + "-" + slugify_unicode(value, sep)}})
    rendered = converter.convert(text)
    if key in ("period1", "period2"):
        chunks = re.split(r'(?=<h2\b)', rendered)
        enhanced = []
        for number, chunk in enumerate(chunks):
            if not chunk.startswith("<h2"):
                enhanced.append(chunk)
                continue
            heading = re.search(r"<h2[^>]*>(.*?)</h2>", chunk, re.S).group(1)
            options = re.search(r"<ul>(.*?)</ul>", chunk, re.S)
            if options:
                items = re.findall(r"<li>(.*?)</li>", options.group(1), re.S)
                if len(items) == 4 and all(re.match(r"[A-D]\. ", item) for item in items):
                    kind = "checkbox" if "모두" in heading else "radio"
                    fields = ['<ul class="options">']
                    for i, item in enumerate(items):
                        fields.append(f'<li><label><input type="{kind}" name="{key}_{number}" value="{chr(65+i)}"><span>{item}</span></label></li>')
                    fields.append("</ul>")
                    chunk = chunk[:options.start()] + "".join(fields) + chunk[options.end():]
            elif "빈칸" in heading:
                marker = '<input class="fill-answer" type="text" placeholder="답을 적은 뒤 아래 해설을 펼치세요" aria-label="빈칸 답안">'
                chunk = chunk.replace("<details", marker + "\n<details", 1)
            enhanced.append(chunk)
        rendered = "\n".join(enhanced)
    return rendered


def build():
    toc = ''.join(f'<a href="#{key}">{html.escape(title)}</a>' for key,title,_ in DOCS)
    sections = []
    anchors = {str(Path(path)): key for key,_,path in DOCS}
    anchors.update({Path(path).name:key for key,_,path in DOCS})
    for key,title,path in DOCS:
        content = render_document(ROOT/path, key)
        sections.append(f'<section id="{key}">{content}</section>')
    code_parts = []
    sources = (sorted((ROOT/"src").glob("*.py")) + sorted((ROOT/"practice").glob("*.py"))
               + sorted((ROOT/"tests").glob("*.py"))
               + [ROOT/"examples/internvl_language.py", ROOT/"examples/vlm_variants.py",
                  ROOT/"validation/unit_tests.txt"])
    for path in sources:
        if path.name == "__init__.py":
            continue
        relative = path.relative_to(ROOT).as_posix()
        key = "code-" + path.stem
        anchors[relative] = key
        anchors["../" + relative] = key
        code_parts.append(f'<details class="code-file" id="{key}"><summary>{html.escape(relative)} · 전체 코드 펼치기</summary><pre><code>{html.escape(path.read_text(encoding="utf-8"))}</code></pre></details>')
    sections.append('<section id="full-code"><h1>전체 Python 소스</h1><p>각 파일은 같은 이름으로 저장하거나 함께 제공된 ZIP을 사용하세요. 펼친 코드 블록은 선택하여 복사할 수 있습니다.</p>' + "\n".join(code_parts) + '</section>')
    body = "\n".join(sections)
    anchors.update({"../"+path:key for path,key in list(anchors.items()) if not path.startswith("../")})
    anchors["STUDY_GUIDE.html"] = "overview"
    for path,key in sorted(anchors.items(), key=lambda item:len(item[0]), reverse=True):
        body = body.replace(f'href="{path}"', f'href="#{key}"')
    script = """<script>
document.getElementById('close').onclick=()=>document.querySelectorAll('details').forEach(d=>d.open=false);
document.getElementById('print').onclick=()=>{document.querySelectorAll('details:not(.code-file)').forEach(d=>d.open=true);window.print()};
</script>"""
    document = f'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AI 3교시 · 120분에 2문제 · 구현과 오류 수정</title><style>{CSS}</style></head><body>
<header><div class="wrap"><div class="tag">3교시 실전 구현 노트 · 2026.11</div><h1>120분에 2문제, 구현과 오류 수정</h1><p>논문 10편 · 실습 요소 50개 · 오류 연습 8개 · 완성형 PyTorch 코드</p><p>왼쪽 목차에서 필요한 논문과 변경 대응표를 찾으세요. 전체 코드는 파일별로 펼쳐 읽을 수 있습니다. GitHub에서 바로 읽을 수 있는 Markdown 설명도 ZIP에 함께 제공합니다.</p><div class="toolbar"><button id="close">모든 해설·코드 접기</button><button id="print">해설 포함 인쇄</button></div></div></header>
<div class="layout"><nav><strong>읽는 순서</strong>{toc}<a href="#full-code">전체 Python 소스</a></nav><main>{body}</main></div>
<footer>자체 제작 학습 자료 · 논문 원본과 시험용 축소 구현의 범위는 각 설명 참조</footer>{script}</body></html>'''
    destination = ROOT/"STUDY_GUIDE.html"
    destination.write_text(document, encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    build()
