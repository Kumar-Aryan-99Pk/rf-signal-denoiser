"""Restyle the RF Workbench UI. Usage: python restyle.py app.py  ->  app_clean.py"""
import re, sys
from pathlib import Path

CSS = '''CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&display=swap');
    html, body, [class*="css"] { font-family: 'IBM Plex Sans', system-ui, sans-serif; }
    .block-container { padding-top: 3.5rem; padding-bottom: 3rem; max-width: 1380px; }

    .hero-banner {
        display: flex; justify-content: space-between; align-items: flex-end;
        flex-wrap: wrap; gap: 1rem;
        border-bottom: 1px solid #D5D9E0; padding-bottom: 1rem; margin-bottom: 1.25rem;
    }
    .hero-title { font-size: 1.6rem; font-weight: 600; color: #1C2330; }
    .hero-subtitle { font-size: 0.9rem; color: #5B6472; margin: 0.25rem 0 0 0; }
    .badge-row { display: flex; gap: 1.25rem; flex-wrap: wrap; }
    .status-pill { font-size: 0.8rem; color: #5B6472; }
    .pill-sim { color: #A15C00; font-weight: 600; }

    .kpi-card { border-top: 2px solid #1C2330; padding: 0.55rem 0 0.4rem 0; }
    .kpi-label { font-size: 0.8rem; color: #5B6472; }
    .kpi-value {
        font-size: 1.4rem; font-weight: 600; color: #1C2330;
        font-variant-numeric: tabular-nums;
    }
    .kpi-sub { font-size: 0.76rem; }

    .family-pill {
        display: inline-block; font-size: 0.76rem; font-weight: 500; color: #FFFFFF;
        padding: 0.15rem 0.55rem; border-radius: 3px; margin: 0 0.4rem 0.35rem 0;
    }
    .section-card { border-left: 3px solid #1F4E79; padding: 0.25rem 0 0.25rem 1rem; margin: 1rem 0; }

    .stTabs [data-baseweb="tab-list"] { gap: 1.5rem; border-bottom: 1px solid #D5D9E0; }
    .stTabs [data-baseweb="tab"] { padding: 0.5rem 0; font-weight: 500; color: #5B6472; }
    .stTabs [aria-selected="true"] { color: #1F4E79; }
    [data-testid="stSidebar"] { border-right: 1px solid #D5D9E0; }
</style>
"""'''

THEME = '''[theme]
base = "light"
primaryColor = "#1F4E79"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F3F4F6"
textColor = "#1C2330"
'''

# Exact text replacements (labels and wording only; widget keys are untouched)
TEXT = [
    ('"Cognitive RF Workbench"', '"Cognitive RF Workbench"'),
    ('"Voice denoiser"', '"Voice denoiser"'),
    ('"Wideband spectrum"', '"Wideband spectrum"'),
    ('"Model comparison"', '"Model comparison"'),
    ('"Narrowband AMC"', '"Narrowband AMC"'),
    ('"Benchmarks"', '"Benchmarks"'),
    ("open the Voice denoiser tab.", "open the Voice denoiser tab."),
    ("open the Model comparison tab.", "open the Model comparison tab."),
    ("### Controls", "### Controls"),
    ("#### Demo presets", "#### Demo presets"),
    ('state = "found" if exists else "missing"', 'state = "found" if exists else "missing"'),
    ('f"{dot} **{info[\'short\']}**: `{info[\'ckpt\']}`"',
     'f"**{info[\'short\']}**: `{info[\'ckpt\']}` ({state})"'),
    ("Live weights", "Live weights"),
    ("Preview mode (simulated outputs)", "Preview mode (simulated outputs)"),
    ("Device: {DEVICE.type.upper()}", "Device: {DEVICE.type.upper()}"),
    ("Main model: CV_MuSeRFNet (1.90M)", "Main model: CV_MuSeRFNet (1.90M)"),
    ("**Original audio**", "**Original audio**"),
    ("**Noisy, demodulated", "**Noisy, demodulated"),
    ("**Denoised by ", "**Denoised by "),
    ("**", "**"),
    # this empty wrapper div never enclosed the widgets; drop it
    ("        st.markdown('<div class=\"section-card\">', unsafe_allow_html=True)\n", ""),
    ('        st.markdown("</div>", unsafe_allow_html=True)\n', ""),
    # keep red/amber status colours, mute the rest
    ('style="color:{accent if accent in ('#EF4444', '#FBBF24') else '#5B6472'};"',
     'style="color:{accent if accent in (\'#EF4444\', \'#FBBF24\') else \'#5B6472\'};"'),
]

# Chart and inline colours (applied after TEXT)
COLOURS = {
    '"plotly_white"': '"plotly_white"', "#FFFFFF": "#FFFFFF", "#FFFFFF": "#FFFFFF",
    "#1C2330": "#1C2330", "#374151": "#374151", "#1F4E79": "#1F4E79",
    "#8A5A83": "#8A5A83", "#B26B00": "#B26B00", "#8A5A83": "#8A5A83",
    "#B8C0CC": "#B8C0CC",
}

EMOJI = re.compile("(?:[\U0001F300-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF][\uFE0F\u20E3]* ?)+")

def main(path):
    src = Path(path)
    code = src.read_text(encoding="utf-8")
    code, n = re.subn(r'CUSTOM_CSS = """.*?"""', lambda m: CSS, code, count=1, flags=re.S)
    missed = [] if n else ["CSS block"]
    code = re.sub(r'\n[ \t]*page_icon="[^"]*",', "", code)
    code = re.sub(r', icon="[^"]*"\)', ")", code)
    for old, new in TEXT:
        if old not in code:
            missed.append(old.strip())
        code = code.replace(old, new)
    for old, new in COLOURS.items():
        code = code.replace(old, new)
    code = EMOJI.sub("", code)
    for old, new in {" to ": " to ", " to ": " to ", ", from ": ", from ", ", ": ", ", ": ": ": "}.items():
        code = code.replace(old, new)

    compile(code, "app_clean.py", "exec")  # stop if anything broke the syntax
    out = src.with_name("app_clean.py")
    out.write_text(code, encoding="utf-8")
    cfg = src.parent / ".streamlit" / "config.toml"
    if cfg.exists():
        print(f"Kept your existing {cfg}. Add this theme to it:\n{THEME}")
    else:
        cfg.parent.mkdir(exist_ok=True)
        cfg.write_text(THEME, encoding="utf-8")
    print(f"Wrote {out}")
    if missed:
        print("Not found (check these by hand):", *missed, sep="\n  ")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "app.py")
