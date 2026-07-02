from playwright.sync_api import sync_playwright
import csv
import re
import time
import requests
from pathlib import Path
from urllib.parse import unquote

BASE_URL = "https://www.sigidwiki.com"
MEDIA_EXTS_RE = r"\.(mp3|ogg|oga|wav|opus|m4a|flac|mp4|webm)(?:\?.*)?$"
IMAGE_EXTS_RE = r"\.(png|jpg|jpeg|gif|webp|svg)(?:\?.*)?$"
SKIP_IQ_DOWNLOAD = {
    "SOLRAD 7B (COSPAR ID- 1965-016D)",  # ~7 GB file, not needed
}

HEADERS = {
    "User-Agent": ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"),
    "Referer": BASE_URL,
}

ROOT            = Path("C:\\Users\\Anass\\Applied Data Science - Utrecht University\\INFOMTADS")
AUDIO_DIR       = ROOT / "raw"
SIGNALS_CSV     = ROOT / "signals.csv"
AUDIO_FILES_CSV = ROOT / "audio_files.csv"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

PAGES = [
    ("Category:Military",         "Military",         "service"),
    ("Category:Aviation",         "Aviation",         "service"),
    ("Category:Satellite",        "Satellite",        "service"),
    ("Category:Radar",            "Radar",            "service"),
    ("Category:Marine",           "Marine",           "service"),
    ("Category:Navigation",       "Navigation",       "service"),
    ("Category:Active",           "Active",           "service"),
    ("Category:Inactive",         "Inactive",         "service"),
    ("Category:Analogue",         "Analogue",         "service"),
    ("Category:Amateur_Radio",    "Amateur Radio",    "service"),
    ("Category:Trunked_Radio",    "Trunked Radio",    "service"),
    ("Category:Numbers_Stations", "Numbers Stations", "service"),
    ("Category:Commercial",       "Commercial",       "service"),
    ("Category:Utility",          "Utility",          "service"),
    ("Category:Time",             "Time",             "service"),
    ("Category:VLF", "VLF", "band"),
    ("Category:LF",  "LF",  "band"),
    ("Category:MF",  "MF",  "band"),
    ("Category:HF",  "HF",  "band"),
    ("Category:VHF", "VHF", "band"),
    ("Category:UHF", "UHF", "band"),
    ("Template:DatabaseUNID", "Unidentified", "unid"),
]

def scrape_signal_page(browser, wiki_url):
    """
    Visit a signal's wiki page once and extract:
      - the I/Q file URL (if any)
      - ALL audio candidate URLs from anywhere in the page content
        (infobox, secondary tables, prose, lists, <audio>/<source>/<video>).
    Returns: {"iq_url": str|None, "audio_candidates": [{"kind": "direct"|"file", "url": str}, ...]}
    """
    if not wiki_url:
        return {"iq_url": None, "audio_candidates": []}

    page = browser.new_page(user_agent=HEADERS["User-Agent"])
    try:
        page.goto(wiki_url, wait_until="networkidle", timeout=30000)
        return page.evaluate(f"""
            () => {{
                const MEDIA_RE = /{MEDIA_EXTS_RE}/i;
                const root = document.querySelector('#mw-content-text');
                if (!root) return {{iq_url: null, audio_candidates: []}};

                // ── I/Q extraction (scan content tables for an "I/Q" row) ──
                let iqUrl = null;
                const rows = root.querySelectorAll('table tr');
                for (const row of rows) {{
                    const cells = row.querySelectorAll('th, td');
                    if (cells.length < 2) continue;
                    const label = cells[0].innerText.trim().toLowerCase();
                    const isIQ = label.includes('i/q')
                              || label.includes('iq file')
                              || label.includes('iq sample')
                              || /(^|\\s)iq(\\s|$)/.test(label);
                    if (!isIQ) continue;
                    for (let i = 1; i < cells.length; i++) {{
                        const links = Array.from(cells[i].querySelectorAll('a[href]'));
                        for (const link of links) {{
                            if (link.classList.contains('new')) continue;
                            const href = link.getAttribute('href');
                            if (!href || href.startsWith('#')) continue;
                            iqUrl = link.href;
                            break;
                        }}
                        if (iqUrl) break;
                    }}
                    if (iqUrl) break;
                }}

                // ── Page-wide audio sweep ──
                const seen = new Set();
                const candidates = [];

                // 1. HTML5 media elements with src
                const mediaEls = root.querySelectorAll('source[src], audio[src], video[src]');
                for (const el of mediaEls) {{
                    const src = el.src || el.getAttribute('src');
                    if (!src || seen.has(src)) continue;
                    if (!MEDIA_RE.test(src)) continue;
                    seen.add(src);
                    candidates.push({{kind: 'direct', url: src}});
                }}

                // 2. Anchor tags — distinguish File: pages from direct media links
                const anchors = root.querySelectorAll('a[href]');
                for (const a of anchors) {{
                    if (a.classList.contains('new')) continue;
                    const href = a.href;
                    if (!href) continue;

                    const isFileLink = /\\/(File|Image):/i.test(href)
                                    || /title=(File|Image):/i.test(href);

                    if (isFileLink) {{
                        // Only include File: links whose URL itself names a media file
                        if (!MEDIA_RE.test(href)) continue;
                        if (seen.has(href)) continue;
                        seen.add(href);
                        candidates.push({{kind: 'file', url: href}});
                    }} else if (MEDIA_RE.test(href)) {{
                        if (seen.has(href)) continue;
                        seen.add(href);
                        candidates.push({{kind: 'direct', url: href}});
                    }}
                }}

                return {{iq_url: iqUrl, audio_candidates: candidates}};
            }}
        """)
    except Exception as e:
        print(f"    could not load signal page: {e}")
        return {"iq_url": None, "audio_candidates": []}
    finally:
        page.close()


def resolve_file_page_generic(browser, url):
    """Resolve any MediaWiki File: page to its direct file URL."""
    page = browser.new_page(user_agent=HEADERS["User-Agent"])
    try:
        page.goto(url, wait_until="networkidle", timeout=30000)
        return page.evaluate("""
            () => {
                const full = document.querySelector('.fullMedia a[href]');
                return full ? full.href : null;
            }
        """)
    except Exception as e:
        print(f"    could not load File: page: {e}")
        return None
    finally:
        page.close()


def safe_name(s):
    return re.sub(r'[<>:"/\\|?*]+', "-", s).strip().strip(".")


def absolutize(src):
    if not src: return None
    if src.startswith("//"): return "https:" + src
    if src.startswith("/"):  return BASE_URL + src
    return src


def download_file(url, dest, session):
    try:
        r = session.get(url, stream=True, timeout=30)
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(8192):
                f.write(chunk)
        if dest.stat().st_size < 1024:
            ctype = r.headers.get("Content-Type", "")
            if "html" in ctype or dest.stat().st_size == 0:
                dest.unlink(missing_ok=True)
                return False
        return True
    except Exception as e:
        print(f"    download failed: {e}")
        return False


def extract_headers(table):
    return table.evaluate("""
        (t) => {
            const cells = t.querySelectorAll(
                'thead th, thead td, tr:first-child th, tr:first-child td'
            );
            return Array.from(cells).map(c => c.innerText.trim());
        }
    """)


def find_audio_col(headers, default=None):
    for i, h in enumerate(headers):
        low = h.lower()
        if "audio" in low or "sample" in low or "sound" in low:
            return i
    return default


def find_waterfall_col(headers, default=None):
    for i, h in enumerate(headers):
        low = h.lower()
        if "waterfall" in low or "spectrogram" in low or "image" in low:
            return i
    return default


def extract_audio(cell):
    """Extract a single audio candidate from a category-table cell (fallback)."""
    return cell.evaluate(f"""
        (cell) => {{
            const RE = /{MEDIA_EXTS_RE}/i;
            const s = cell.querySelector('source[src]');
            if (s && s.getAttribute('src')) return {{kind:'direct', url:s.src}};
            const m = cell.querySelector('audio[src], video[src]');
            if (m && m.src) return {{kind:'direct', url:m.src}};
            const d = Array.from(cell.querySelectorAll('a[href]'))
                .find(a => RE.test(a.href));
            if (d) return {{kind:'direct', url:d.href}};
            const f = Array.from(cell.querySelectorAll('a[href]'))
                .find(a => /\\/(File|Image):/i.test(a.href)
                        || /title=(File|Image):/i.test(a.href));
            if (f && !f.classList.contains('new'))
                return {{kind:'file', url:f.href}};
            return {{kind:'none', url:null}};
        }}
    """)


def extract_waterfall(cell):
    """
    Return the waterfall image URL from a cell.
    Tries <img> first (rewriting MediaWiki thumb URLs to full-size),
    then falls back to a File: page link.
    """
    return cell.evaluate(f"""
        (cell) => {{
            const IMG_RE = /{IMAGE_EXTS_RE}/i;

            // 1. <img> — rewrite thumbnail path to full-size original
            const img = cell.querySelector('img[src]');
            if (img && img.src) {{
                let url = img.src;
                const m = url.match(/^(.*)\\/thumb\\/(.*)\\/[^/]+$/);
                if (m) url = m[1] + '/' + m[2];
                return {{kind:'direct', url:url}};
            }}

            // 2. Direct image link
            const d = Array.from(cell.querySelectorAll('a[href]'))
                .find(a => IMG_RE.test(a.href));
            if (d) return {{kind:'direct', url:d.href}};

            // 3. File: page (resolve later)
            const f = Array.from(cell.querySelectorAll('a[href]'))
                .find(a => /\\/(File|Image):/i.test(a.href)
                        || /title=(File|Image):/i.test(a.href));
            if (f && !f.classList.contains('new'))
                return {{kind:'file', url:f.href}};

            return {{kind:'none', url:null}};
        }}
    """)


def resolve_file_page(browser, url, image=False):
    """Return the direct media URL from a MediaWiki File: page."""
    page = browser.new_page(user_agent=HEADERS["User-Agent"])
    try:
        page.goto(url, wait_until="networkidle", timeout=30000)
        pattern = IMAGE_EXTS_RE if image else MEDIA_EXTS_RE
        return page.evaluate(f"""
            () => {{
                const RE = /{pattern}/i;
                const full = document.querySelector('.fullMedia a[href]');
                if (full) return full.href;
                const fileImg = document.querySelector('#file img[src], .fullImageLink img[src]');
                if (fileImg) return fileImg.src;
                const s = document.querySelector('source[src]');
                if (s) return s.src;
                const m = document.querySelector('audio[src], video[src]');
                if (m) return m.src;
                const link = Array.from(document.querySelectorAll('a[href]'))
                    .find(a => RE.test(a.href));
                return link ? link.href : null;
            }}
        """)
    except Exception as e:
        print(f"    could not load File: page: {e}")
        return None
    finally:
        page.close()

def scrape_page(page_rel_url, label, bucket, registry, browser, session):
    url = f"{BASE_URL}/wiki/{page_rel_url}"
    print(f"\n=== {label}  ({url}) ===")
    page = browser.new_page(user_agent=HEADERS["User-Agent"])
    try:
        page.goto(url, wait_until="networkidle", timeout=60000)
    except Exception as e:
        print(f"failed to load: {e}")
        page.close()
        return

    tables = page.locator("#mw-content-text table").all()
    if not tables:
        print("no table on page")
        page.close()
        return

    table = tables[1] if len(tables) > 1 else tables[0]
    headers = extract_headers(table)
    header_keys = [re.sub(r"\W+", "_", h.lower()).strip("_") for h in headers]
    audio_col     = find_audio_col(headers)
    waterfall_col = find_waterfall_col(headers)
    print(f"columns: {headers}  (audio={audio_col}, waterfall={waterfall_col})")

    rows = table.locator("tbody tr").all()
    for row in rows[1:]:
        cols = row.locator("td").all()
        if not cols:
            continue
        if audio_col is None or len(cols) <= audio_col:
            continue
        name = cols[0].inner_text().strip()
        if not name:
            continue
        signal_id = safe_name(name)

        if signal_id in registry:
            entry = registry[signal_id]
            if bucket == "service" and label not in entry["services"]:
                entry["services"].append(label)
            elif bucket == "band" and label not in entry["bands"]:
                entry["bands"].append(label)
            continue

        try:
            wiki_href = cols[0].locator("a").first.get_attribute("href", timeout=500)
            wiki_url = absolutize(wiki_href)
        except Exception:
            wiki_url = None

        row_text = [c.inner_text().strip() for c in cols]
        field_values = {}
        for i, (k, v) in enumerate(zip(header_keys, row_text)):
            if i in (0, audio_col, waterfall_col) or not k:
                continue
            field_values[k] = v

        entry = {
            **field_values,
            "signal_id":      signal_id,
            "name":           name,
            "source_type":    "unidentified" if bucket == "unid" else "identified",
            "services":       [label] if bucket == "service" else [],
            "bands":          [label] if bucket == "band"    else [],
            "wiki_url":       wiki_url,
            "waterfall_url":  None,
            "waterfall_file": None,
            "iq_url":         None,
            "iq_file":        None,
            "audio_records":  [],   # filled below
        }

        signal_folder = AUDIO_DIR / signal_id

        candidates = []
        seen_urls  = set()

        result = extract_audio(cols[audio_col]) or {"kind": "none", "url": None}
        if result.get("kind") != "none" and result.get("url"):
            candidates.append({"kind": result["kind"], "url": result["url"]})
            seen_urls.add(result["url"])

        iq_src = None
        if entry["wiki_url"]:
            page_data = scrape_signal_page(browser, entry["wiki_url"])
            iq_src = page_data.get("iq_url")
            for cand in page_data.get("audio_candidates", []):
                if cand["url"] in seen_urls:
                    continue
                seen_urls.add(cand["url"])
                candidates.append(cand)

        if not candidates:
            print(f"  · {name}  (no audio)")

        resolved_seen = set()
        used_names    = set()
        audio_idx     = 0

        for cand in candidates:
            src = cand["url"]
            if cand["kind"] == "file":
                src = resolve_file_page(browser, src, image=False)
            src = absolutize(src)
            if not src:
                continue
            if src in resolved_seen:
                continue
            resolved_seen.add(src)

            audio_idx += 1
            audio_id = f"{signal_id}__{audio_idx:02d}"

            if "sigidwiki.com" not in src:
                print(f"    · {audio_id}: external ({src})")
                entry["audio_records"].append({
                    "audio_id":   audio_id,
                    "audio_url":  src,
                    "audio_file": None,
                })
                continue

            base = unquote(src.split("/")[-1].split("?")[0]) or f"{signal_id}_audio.bin"
            base = safe_name(base)
            if base in used_names:
                stem = Path(base).stem
                ext  = Path(base).suffix or ".bin"
                i = 2
                while f"{stem}_{i}{ext}" in used_names:
                    i += 1
                base = f"{stem}_{i}{ext}"
            used_names.add(base)

            signal_folder.mkdir(exist_ok=True)
            dest = signal_folder / base
            rel  = str(dest.relative_to(ROOT))

            if dest.exists() and dest.stat().st_size > 0:
                print(f"    ✓ {audio_id}: {base}  (already downloaded)")
                entry["audio_records"].append({
                    "audio_id": audio_id, "audio_url": src, "audio_file": rel
                })
            else:
                print(f"    ↓ {audio_id}: {base}")
                if download_file(src, dest, session):
                    entry["audio_records"].append({
                        "audio_id": audio_id, "audio_url": src, "audio_file": rel
                    })
                else:
                    entry["audio_records"].append({
                        "audio_id": audio_id, "audio_url": src, "audio_file": None
                    })
                time.sleep(0.3)

        if waterfall_col is not None and len(cols) > waterfall_col:
            wf = extract_waterfall(cols[waterfall_col]) or {"kind": "none", "url": None}
            wkind, wsrc = wf.get("kind"), wf.get("url")

            if wkind != "none" and wsrc:
                if wkind == "file":
                    wsrc = resolve_file_page(browser, wsrc, image=True)
                wsrc = absolutize(wsrc)
                if wsrc:
                    wfilename = unquote(wsrc.split("/")[-1].split("?")[0]) or f"{signal_id}.png"
                    signal_folder.mkdir(exist_ok=True)
                    wdest = signal_folder / wfilename
                    if wdest.exists() and wdest.stat().st_size > 0:
                        print(f"    ✓ waterfall already downloaded")
                        entry["waterfall_url"]  = wsrc
                        entry["waterfall_file"] = str(wdest.relative_to(ROOT))
                    else:
                        print(f"    ↓ waterfall: {wfilename}")
                        if download_file(wsrc, wdest, session):
                            entry["waterfall_url"]  = wsrc
                            entry["waterfall_file"] = str(wdest.relative_to(ROOT))
                        time.sleep(0.3)

        if iq_src:
            if re.search(r'(^|/|title=)(File|Image):', iq_src, re.IGNORECASE):
                iq_src = resolve_file_page_generic(browser, iq_src)
            iq_src = absolutize(iq_src)
            if iq_src:
                entry["iq_url"] = iq_src
                if signal_id in SKIP_IQ_DOWNLOAD:
                    print(f"    ⊘ I/Q skipped for {signal_id} (in SKIP_IQ_DOWNLOAD)")
                elif "sigidwiki.com" in iq_src:
                    iq_filename = unquote(iq_src.split("/")[-1].split("?")[0]) or f"{signal_id}_iq.bin"
                    signal_folder.mkdir(exist_ok=True)
                    iq_dest = signal_folder / iq_filename
                    if iq_dest.exists() and iq_dest.stat().st_size > 0:
                        print(f"    ✓ I/Q already downloaded")
                        entry["iq_file"] = str(iq_dest.relative_to(ROOT))
                    else:
                        print(f"    ↓ I/Q: {iq_filename}")
                        if download_file(iq_src, iq_dest, session):
                            entry["iq_file"] = str(iq_dest.relative_to(ROOT))
                        time.sleep(0.3)
                else:
                    print(f"    · I/Q hosted externally: {iq_src}")

        registry[signal_id] = entry

    page.close()

def write_signals(registry, path):
    """One row per signal (no audio columns — those live in audio_files.csv)."""
    rows = []
    for e in registry.values():
        r = dict(e)
        r["services"] = ", ".join(e["services"])
        r["bands"]    = ", ".join(e["bands"])
        r.pop("audio_records", None)
        rows.append(r)

    fixed = ["signal_id", "name", "source_type", "services", "bands",
             "waterfall_file", "waterfall_url",
             "iq_file", "iq_url",
             "wiki_url"]
    extra = sorted({k for r in rows for k in r.keys()} - set(fixed))
    fields = fixed + extra

    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

def write_audio_files(registry, path):
    """One row per audio file, joined to signals by signal_id."""
    fields = ["audio_id", "signal_id", "audio_file", "audio_url"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for sid, e in registry.items():
            for rec in e.get("audio_records", []):
                w.writerow({"signal_id": sid, **rec})

def main():
    session = requests.Session()
    session.headers.update(HEADERS)
    registry = {}

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        for rel_url, label, bucket in PAGES:
            try:
                scrape_page(rel_url, label, bucket, registry, browser, session)
            except Exception as e:
                print(f"ERROR on {label}: {e}")
            write_signals(registry, SIGNALS_CSV)
            write_audio_files(registry, AUDIO_FILES_CSV)
            time.sleep(1)
        browser.close()

    total_audio = sum(len(e.get("audio_records", [])) for e in registry.values())
    print(f"\nDone. {len(registry)} unique signals, {total_audio} audio files.")
    print(f"  signals     → {SIGNALS_CSV}")
    print(f"  audio_files → {AUDIO_FILES_CSV}")

if __name__ == "__main__":
    main()