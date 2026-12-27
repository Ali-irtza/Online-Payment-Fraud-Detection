"""Optional browser check: BASE_URL=http://localhost:8000 python -m scripts.smoke_browser.

Install playwright and its Chromium browser first. BROWSER_EXECUTABLE can select
an already installed browser. Screenshots are written to docs/.
"""
import os
from pathlib import Path
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

from playwright.sync_api import sync_playwright


def main():
    server = None
    url = os.environ.get("BASE_URL")
    if not url:
        server = ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory="dist"))
        Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}"
    with sync_playwright() as p:
        options = {"headless": True}
        if os.environ.get("BROWSER_EXECUTABLE"):
            options["executable_path"] = os.environ["BROWSER_EXECUTABLE"]
        if os.environ.get("BROWSER_PROXY"):
            options["proxy"] = {"server": os.environ["BROWSER_PROXY"]}
        browser = p.chromium.launch(**options)
        page = browser.new_page(viewport={"width": 1440, "height": 1100},
                                ignore_https_errors=os.environ.get("BROWSER_IGNORE_HTTPS_ERRORS") == "1")
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(url)
        page.get_by_text("● Model ready · local inference", exact=True).wait_for()
        # After page assets load, inference and CSV processing must make no requests.
        requests = []
        page.on("request", lambda request: requests.append(request.url))
        page.locator("#check").click()
        assert page.locator("#decision").inner_text() == "Below the review threshold"
        page.locator("#example-review").click()
        assert page.locator("#decision").inner_text() == "Review suggested"
        page.locator("#example-normal").click()
        assert page.locator("#decision").inner_text() == "Below the review threshold"
        page.locator("#csv-file").set_input_files("data/example_transactions.csv")
        page.locator("#batch-result").wait_for(state="visible")
        assert page.locator("#batch-table tbody tr").count() == 5
        with page.expect_download() as download:
            page.locator("#download-results").click()
        assert "CASH_OUT,5000000" in download.value.path().read_text()
        page.locator("#csv-file").set_input_files({
            "name": "bad.csv", "mimeType": "text/csv",
            "buffer": b"type,amount,name\nPAYMENT,1,A",
        })
        page.locator("#csv-error").wait_for(state="visible")
        assert not page.locator("#batch-result").is_visible()
        assert not requests, requests
        page.locator("#csv-file").set_input_files([])
        page.locator("#example-review").click()
        Path("docs").mkdir(exist_ok=True)
        page.screenshot(path="docs/demo-desktop.png", full_page=True)
        page.set_viewport_size({"width": 390, "height": 844})
        page.screenshot(path="docs/demo-mobile.png", full_page=True)
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        assert not errors, errors
        print("Passed: desktop/mobile, predictions, batch CSV/download, malformed CSV, no inference requests or JS errors.")
        browser.close()
    if server:
        server.shutdown()


if __name__ == "__main__":
    main()
