#!/usr/bin/env python3
"""Apply replacements.py to index.html + main.js; preserve HTML/JS identifiers."""
import importlib.util
import re
import sys
from pathlib import Path

FONT_LINK_OLD = (
    "href=\"https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800"
    "&family=JetBrains+Mono:ital,wght@0,400;0,500;1,400&display=swap\" rel=\"stylesheet\">"
)
FONT_LINK_NEW = (
    'href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800'
    '&family=JetBrains+Mono:ital,wght@0,400;0,500;1,400'
    '&family=Noto+Sans+SC:wght@400;500;600;700&display=swap" rel="stylesheet">'
)

# Substrings that must not be replaced inside identifiers / attributes
SKIP_IF_OLD = frozenset({
    'min', 'max', 'Model', 'Models', 'model', 'models', 'Code', 'Docs', 'Voice',
    'Vision', 'Memory', 'Search', 'Research', 'write', 'writer', 'Thinking',
    'Agent', 'agentic', 'Layer', 'Layer', 'Step', 'Loss', 'Forward', 'Intro',
    'Problem', 'Neuron', 'Layers', 'Derivatives', 'Backprop', 'Repeat', 'Reset',
    'Output', 'Input', 'Hidden', 'Bias', 'Weight', 'Source', 'Demos', 'Concepts',
})

SKIP_IF_LEN_LT = 5  # skip very short english tokens unless whitelisted


def load_replacements(path: Path):
    spec = importlib.util.spec_from_file_location('replacements', path)
    mod = import_module_from_spec(spec)
    spec.loader.exec_module(mod)
    pairs = []
    for old, new in mod.REPLACEMENTS:
        if len(old) < SKIP_IF_LEN_LT and old not in ('Intro', 'Loss', 'Bias', 'Step'):
            continue
        if old.strip() in SKIP_IF_OLD:
            continue
        pairs.append((old, new))
    return sorted(pairs, key=lambda x: -len(x[0]))


def import_module_from_spec(spec):
    mod = importlib.util.module_from_spec(spec)
    return mod


def apply(content: str, pairs) -> str:
    import re
    # Priority phrases (may contain HTML breaks — handle variants)
    content = content.replace('Deep Research', '深度研究')
    content = content.replace('Deep<br><span>Research</span>', 'Deep<br><span>深度研究</span>')
    content = content.replace('Deep<br>Re搜索', 'Deep<br><span>深度研究</span>'.replace('<span>', '').replace('</span>', ''))
    content = content.replace('Deep<br><span>Re搜索</span>', 'Deep<br><span>深度研究</span>')

    # Protect whole-word Research/research from substring rules like search→搜索
    content = re.sub(r'\bResearch\b', '\x00RESEARCH\x00', content)
    content = re.sub(r'\bresearch\b', '\x00research\x00', content)

    skip_substrings = {'search', 'Search'}
    for old, new in pairs:
        if old in skip_substrings:
            continue
        if old in content:
            content = content.replace(old, new)

    content = content.replace('\x00RESEARCH\x00', '研究')
    content = content.replace('\x00research\x00', '研究')
    # Whole-word search replacements (after Research protected)
    content = re.sub(r'\bSearch\b', '搜索', content)
    content = re.sub(r'\bsearch\b', '搜索', content)

    # Cleanup any prior corruption
    content = content.replace('Re搜索', '研究')
    content = content.replace('Deep 研究', '深度研究')
    return content


def restore_html_attrs(translated: str, original: str) -> str:
    """Restore id/data-section/class names and HTML attribute names from original."""
    out = translated

    # Pair id attributes in document order
    orig_id_list = re.findall(r'\bid="(s-[^"]+)"', original)
    trans_id_list = re.findall(r'\bid="(s-[^"]+)"', out)
    if len(orig_id_list) == len(trans_id_list):
        for bad, good in zip(trans_id_list, orig_id_list):
            if bad != good:
                out = out.replace(f'id="{bad}"', f'id="{good}"', 1)

    orig_ds = re.findall(r'data-section="(s-[^"]+)"', original)
    trans_ds = re.findall(r'data-section="(s-[^"]+)"', out)
    if len(orig_ds) == len(trans_ds):
        for bad, good in zip(trans_ds, orig_ds):
            if bad != good:
                out = out.replace(f'data-section="{bad}"', f'data-section="{good}"', 1)

    # Restore class names containing corrupted substrings
    class_fixes = [
        ('type写作r-wrap', 'typewriter-wrap'),
        ('模型-families-grid', 'model-families-grid'),
    ]
    for bad, good in class_fixes:
        out = out.replace(bad, good)

    # Restore HTML attribute names corrupted by translating "min"
    attr_fixes = [
        ('aria-value最小', 'aria-valuemin'),
        (' aria-value最小=', ' aria-valuemin='),
        (' 最小="', ' min="'),
    ]
    for bad, good in attr_fixes:
        out = out.replace(bad, good)

    return out


def patch_css(css: str) -> str:
    for var in ('--df', '--ds', '--db'):
        css = css.replace(
            f"{var}:'Inter',-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;",
            f"{var}:'Noto Sans SC','Inter',-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;",
        )
    return css


def process(part_dir: Path):
    rep = part_dir / 'replacements.py'
    if not rep.exists():
        print(f'Skip {part_dir}: no replacements.py')
        return

    pairs = load_replacements(rep)
    for name in ('index.html', 'main.js'):
        fp = part_dir / name
        orig = part_dir / f'{name}.orig'
        if not orig.exists() and fp.exists():
            orig.write_text(fp.read_text(encoding='utf-8'), encoding='utf-8')
        src = orig.read_text(encoding='utf-8')
        out = apply(src, pairs)
        if name == 'index.html':
            out = restore_html_attrs(out, src)
            out = out.replace('lang="en"', 'lang="zh-CN"')
            out = out.replace(FONT_LINK_OLD, FONT_LINK_NEW)
            # Nav labels missed by filtered short tokens
            nav_fixes = [
                ('data-section="s-intro" aria-current="true">Intro</button>', 'data-section="s-intro" aria-current="true">引言</button>'),
                ('data-section="s-models">Models</button>', 'data-section="s-models">模型</button>'),
                ('data-section="s-thinking">Thinking</button>', 'data-section="s-thinking">思考</button>'),
                ('data-section="s-search">Search</button>', 'data-section="s-search">搜索</button>'),
                ('data-section="s-research">Research</button>', 'data-section="s-research">研究</button>'),
                ('data-section="s-research">Re搜索</button>', 'data-section="s-research">研究</button>'),
                ('data-section="s-docs">Docs</button>', 'data-section="s-docs">文档</button>'),
                ('data-section="s-code">Code</button>', 'data-section="s-code">代码</button>'),
                ('data-section="s-voice">Voice</button>', 'data-section="s-voice">语音</button>'),
                ('data-section="s-vision">Vision</button>', 'data-section="s-vision">视觉</button>'),
                ('data-section="s-memory">Memory</button>', 'data-section="s-memory">记忆</button>'),
                ('<dt class="stat-lbl">Models</dt>', '<dt class="stat-lbl">模型</dt>'),
                ('<span class="tag tag-p">Models</span>', '<span class="tag tag-p">模型</span>'),
                ('<span class="tag tag-a">Search</span>', '<span class="tag tag-a">搜索</span>'),
                ('<span class="tag tag-c">Research</span>', '<span class="tag tag-c">研究</span>'),
            ]
            for a, b in nav_fixes:
                out = out.replace(a, b)
        fp.write_text(out, encoding='utf-8')
        print(f'  {name}: {len(pairs)} rules applied')

    css_fp = part_dir / 'style.css'
    if css_fp.exists():
        css_fp.write_text(patch_css(css_fp.read_text(encoding='utf-8')), encoding='utf-8')

    print(f'Done: {part_dir}')


def main():
    root = Path(__file__).parent
    dirs = [root / 'how-to-use-llms', root / 'neural-networks']
    if len(sys.argv) > 1:
        dirs = [Path(p) for p in sys.argv[1:]]
    for d in dirs:
        process(d)


if __name__ == '__main__':
    main()
