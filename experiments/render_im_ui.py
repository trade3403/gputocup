"""Render only static audited HTML, with JS and network disabled."""
import json
from pathlib import Path

from playwright.sync_api import sync_playwright
from im_ui_cpu import HOLDOUT, extract_html, score

SIZES = [(320, 568), (375, 667), (390, 844), (430, 932), (768, 1024)]

def main():
    for directory in sorted(Path("results").iterdir()):
        if not directory.is_dir():
            continue
        report = []
        with sync_playwright() as p:
            browser = p.chromium.launch()
            try:
                for path in sorted(directory.glob("*.txt")):
                    if path.stem not in {"before-1","before-2","after-1","after-2"}:
                        continue
                    i = int(path.stem[-1])-1
                    _, words, tags, _ = HOLDOUT[i]
                    raw = path.read_text()
                    audit = score(raw,words,tags)
                    if not audit["render_eligible"]:
                        report.append(dict(sample=path.stem, status="skipped", reason="incomplete or unsafe HTML"))
                        continue
                    html = extract_html(raw)
                    # Put CSP first; the model's code cannot run script or access external resources.
                    html = ('<!doctype html><meta http-equiv="Content-Security-Policy" '
                            'content="default-src &apos;none&apos;; style-src &apos;unsafe-inline&apos;; '
                            'form-action &apos;none&apos;; base-uri &apos;none&apos;">' + html)
                    for w,h in SIZES:
                        context = browser.new_context(viewport={"width":w,"height":h},
                            device_scale_factor=1, java_script_enabled=False,
                            offline=True, service_workers="block", accept_downloads=False)
                        context.route("**/*",lambda route: route.abort())
                        page = context.new_page()
                        try:
                            page.set_content(html,wait_until="domcontentloaded",timeout=5000)
                            png = f"{path.stem}-{w}x{h}.png"
                            page.screenshot(path=str(directory/png),timeout=5000)
                            report.append(dict(sample=path.stem,viewport=[w,h],status="rendered",file=png))
                        except Exception as exc:
                            report.append(dict(sample=path.stem,viewport=[w,h],status="failed",
                                               reason=str(exc)[:500]))
                        finally:
                            context.close()
            finally:
                browser.close()
        (directory/"render-report.json").write_text(json.dumps(report,indent=2))
        print(json.dumps(report,indent=2),flush=True)

if __name__ == "__main__":
    main()
