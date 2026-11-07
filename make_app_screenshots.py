"""
Take the prototype's screenshots for the report and the slides, automatically.

Starts the real app with `streamlit run`, drives it in a headless Chromium browser,
and saves:

  report/figures/app_analyze.png    the Analyze tab
  report/figures/app_attack.png     the Attack demo tab, after running PGD at 8/255
  report/figures/app_results.png    the top of the Results tab
  presentation/assets/app_analyze.png   the same two tabs, fitted (padded, never cut) to
  presentation/assets/app_attack.png    exactly 2.19:1, the frame build_slides.js uses
  results/ui_screenshots/desktop_*.png  full-page captures, for reference

Taking them by script means they can be retaken whenever the app changes, and that
they always show the real app on the default demo image, not a mock-up.

Needs:  pip install playwright   then   python -m playwright install chromium
Run:    python make_app_screenshots.py      (about 2 minutes; loads the models once)
"""
import io
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "report" / "figures"
SLIDES = ROOT / "presentation" / "assets"
FULL = ROOT / "results" / "ui_screenshots"

WIDTH, HEIGHT = 1440, 1000          # report frame width, and the cap on its height
# Streamlit scrolls its content inside an inner container, so the browser "page" is
# only as tall as the window and nothing below it is ever captured. A tall window puts
# every tab's full content on screen at once.
WINDOW_HEIGHT = 2800
SCALE = 2                           # retina-sharp, so print and projection stay crisp
SLIDE_ASPECT = 2.19                 # build_slides.js: h = w / 2.19
ATTACK, EPS = "PGD", 8              # the attack shown in the report and slides
LOAD_TIMEOUT = 240_000              # first load includes the CLIP weights


def free_port():
    with socket.socket() as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]


def wait_for_server(url, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if urllib.request.urlopen(url + "/_stcore/health", timeout=2).read() == b"ok":
                return
        except OSError:
            time.sleep(1)
    raise SystemExit("the Streamlit server did not come up")


def settle(page):
    """Wait until Streamlit has finished re-running the script."""
    page.wait_for_timeout(500)
    page.wait_for_function(
        "() => !document.querySelector('[data-testid=\"stStatusWidget\"] [data-testid]')"
        " && !document.querySelector('[data-testid=\"stSpinner\"]')",
        timeout=LOAD_TIMEOUT)
    page.wait_for_timeout(800)


def open_tab(page, name):
    page.get_by_role("tab", name=name).click()
    settle(page)


def panel_box(page):
    """Bounding box of the visible tab panel, in page coordinates."""
    panel = page.locator('[role="tabpanel"]:not([hidden])').first
    panel.scroll_into_view_if_needed()
    page.wait_for_timeout(300)
    box = panel.bounding_box()
    scroll = page.evaluate("() => ({x: window.scrollX, y: window.scrollY})")
    # The panel's own box can stop short of its last image or wrapped line, so the
    # bottom is the lowest point of anything inside it.
    lowest = panel.evaluate(
        "el => Math.max(...[el, ...el.querySelectorAll('*')]"
        ".map(e => e.getBoundingClientRect().bottom))")
    return {"x": box["x"] + scroll["x"], "y": box["y"] + scroll["y"],
            "width": box["width"], "height": lowest - box["y"]}


def region(page, top, bottom, pad=16):
    """PNG bytes of the full-width content column between two page y-coordinates."""
    col = page.locator('[data-testid="stMainBlockContainer"]').first.bounding_box()
    sy = page.evaluate("() => window.scrollY")
    x0 = col["x"] - pad
    return page.screenshot(full_page=True, clip={
        "x": x0, "y": top - pad, "width": col["width"] + 2 * pad,
        "height": bottom - top + 2 * pad})


def tabs_top(page):
    """Page y of the tab bar, so a frame starts cleanly at the tabs."""
    box = page.locator('[data-baseweb="tab-list"]').first.bounding_box()
    return box["y"] + page.evaluate("() => window.scrollY")


def save_report(png, path, max_h=None):
    img = Image.open(io.BytesIO(png))
    if max_h and img.height > max_h * SCALE:
        img = img.crop((0, 0, img.width, max_h * SCALE))
    img.save(path)


def save_slide(png, path):
    """Fit the region into the slide's exact 2.19:1 frame without cutting anything:
    pad with white if it is too tall, never crop."""
    img = Image.open(io.BytesIO(png)).convert("RGB")
    w, h = img.size
    if w / h < SLIDE_ASPECT:
        canvas = Image.new("RGB", (round(h * SLIDE_ASPECT), h), "white")
        canvas.paste(img, ((canvas.width - w) // 2, 0))
        img = canvas
    elif w / h > SLIDE_ASPECT:
        canvas = Image.new("RGB", (w, round(w / SLIDE_ASPECT)), "white")
        canvas.paste(img, (0, (canvas.height - h) // 2))
        img = canvas
    img.save(path)


def main():
    for d in (REPORT, SLIDES, FULL):
        d.mkdir(parents=True, exist_ok=True)

    port = free_port()
    url = f"http://localhost:{port}"
    server = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "app.py", "--server.headless", "true",
         "--server.port", str(port), "--browser.gatherUsageStats", "false"],
        cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_for_server(url)
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": WIDTH, "height": WINDOW_HEIGHT},
                                    device_scale_factor=SCALE)
            page.goto(url)
            # the first run loads the models; it is done when the verdicts appear
            page.get_by_text("Attack detector", exact=True).first.wait_for(
                timeout=LOAD_TIMEOUT)
            page.get_by_text("Verdicts").wait_for(timeout=LOAD_TIMEOUT)
            settle(page)
            page.screenshot(path=str(FULL / "desktop_1_analyze.png"), full_page=True)

            # ---- Analyze ----
            box = panel_box(page)
            bottom = box["y"] + box["height"]
            save_report(region(page, tabs_top(page), bottom), REPORT / "app_analyze.png")
            # start at the "Image" heading, below the tab underline
            heading = page.get_by_text("Image", exact=True).first.bounding_box()
            heading_y = heading["y"] + page.evaluate("() => window.scrollY")
            save_slide(region(page, heading_y, bottom), SLIDES / "app_analyze.png")
            print("  Analyze      saved")

            # ---- Attack demo, after running the attack ----
            open_tab(page, "Attack demo")
            panel = page.locator('[role="tabpanel"]:not([hidden])').first
            # PGD and 8/255 are the app's defaults. Clicking a selected segmented-control
            # option DEselects it, so they are left alone rather than clicked.
            panel.get_by_role("button", name=f"Run {ATTACK} (eps = {EPS}/255)").click()
            page.get_by_text("Largest change to any pixel").wait_for(timeout=LOAD_TIMEOUT)
            settle(page)
            page.screenshot(path=str(FULL / "desktop_2b_attack_result.png"), full_page=True)
            box = panel_box(page)
            bottom = box["y"] + box["height"]
            save_report(region(page, tabs_top(page), bottom), REPORT / "app_attack.png")
            # the slide shows the result, not the controls: from Before to the end
            before = page.get_by_text("Before", exact=True).first.bounding_box()
            sy = page.evaluate("() => window.scrollY")
            save_slide(region(page, before["y"] + sy, bottom), SLIDES / "app_attack.png")
            print(f"  Attack demo  saved ({ATTACK} at {EPS}/255)")

            # ---- Results ----
            open_tab(page, "Results")
            page.get_by_text("Classifier accuracy (CLIP + MLP)").wait_for(
                timeout=LOAD_TIMEOUT)
            settle(page)
            page.screenshot(path=str(FULL / "desktop_3_results.png"), full_page=True)
            top = tabs_top(page)
            save_report(region(page, top, top + HEIGHT), REPORT / "app_results.png",
                        max_h=HEIGHT)
            print("  Results      saved")
            browser.close()
    finally:
        server.terminate()
        try:
            server.wait(timeout=20)
        except subprocess.TimeoutExpired:
            server.kill()

    print("")
    for d in (REPORT, SLIDES):
        for f in sorted(d.glob("app_*.png")):
            from PIL import Image
            w, h = Image.open(f).size
            print(f"  {f.relative_to(ROOT)}  {w} x {h}  ({w / h:.2f}:1)")


if __name__ == "__main__":
    main()
