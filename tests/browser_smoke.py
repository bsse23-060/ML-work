from pathlib import Path
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from functools import partial
from threading import Thread
from playwright.sync_api import sync_playwright
import os

root = Path(__file__).resolve().parents[1] / 'docs'
server = ThreadingHTTPServer(('127.0.0.1', 0), partial(SimpleHTTPRequestHandler, directory=root))
Thread(target=server.serve_forever, daemon=True).start()
try:
    with sync_playwright() as p:
        launch = {'headless': True}
        if os.getenv('CHROMIUM_PATH'):
            launch['executable_path'] = os.environ['CHROMIUM_PATH']
        elif os.getenv('PLAYWRIGHT_CHANNEL'):
            launch['channel'] = os.environ['PLAYWRIGHT_CHANNEL']
        browser = p.chromium.launch(**launch)
        page = browser.new_page(viewport={'width':390,'height':844})
        errors, failures = [], []
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.on('response', lambda r: failures.append(r.url) if r.status >= 400 else None)
        page.goto(f'http://127.0.0.1:{server.server_port}/')
        page.locator('#pointRows tr').first.wait_for(state='attached')
        page.get_by_text('Inspect individual assignments',exact=True).click()
        assert page.locator('#pointRows tr').count() == 6
        assert page.locator('#graph circle').count() == 3
        assert page.locator('#graph polygon').count() == 3
        assert 'Total assigned distance' in page.locator('#distanceTotal').inner_text()
        page.locator('#metric').select_option('manhattan')
        page.locator('#step').click()
        assert 'Iteration 1' in page.locator('#status').inner_text()
        assert page.locator('#pointRows tr').count() == 6
        page.locator('#dataset').click()
        assert page.locator('#pointRows tr').first.locator('td').nth(1).inner_text() == '1.00, 4.00'
        page.get_by_text('Use your own data',exact=True).click()
        page.locator('#customPoints').fill('x,y\n-40,100\n-30,90\n12,-3\n14,-4')
        page.locator('#applyPoints').click()
        assert page.locator('#pointRows tr').count() == 4
        assert 'Custom input' in page.locator('#source').inner_text()
        page.locator('#step').click()
        assert 'Iteration 1' in page.locator('#status').inner_text()
        page.locator('#customPoints').fill('1,2\n3,invalid')
        page.locator('#applyPoints').click()
        assert page.locator('#inputError').inner_text()
        assert page.locator('#pointRows tr').count() == 4
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth+1')
        page.locator('#metric').select_option('cosine')
        page.locator('#customPoints').fill('x,y\n1e-200,0\n-1e-200,0')
        page.locator('#applyPoints').click()
        rows = page.locator('#pointRows tr')
        assert rows.count() == 2
        assert rows.nth(0).locator('td').nth(1).inner_text() == '1e-200, 0.00'
        assert rows.nth(1).locator('td').nth(1).inner_text() == '-1e-200, 0.00'
        assert [rows.nth(i).locator('td').nth(2).inner_text() for i in range(2)] == ['1','2']
        assert page.locator('#graph circle').count() == 1
        assert page.locator('#graph polygon').count() == 1
        centres = page.locator('#graph rect').all()[1:]
        assert abs(float(centres[0].get_attribute('x'))-float(centres[1].get_attribute('x'))) == 250
        with page.expect_download() as info:
            page.locator('#exportActive').click()
        import json
        report=json.loads(info.value.path().read_text())
        assert [r['coordinates'] for r in report['assignments']] == [[1e-200,0],[-1e-200,0]]
        assert [r['distance'] for r in report['assignments']] == [0,0]
        page.locator('#metric').select_option('euclidean')
        page.locator('#customPoints').fill('x,y\n1e-12,0\n2e-12,0\n4e-12,0')
        page.locator('#applyPoints').click()
        assert '1.000e-12' in page.locator('#distanceTotal').inner_text()
        page.set_viewport_size({'width':320,'height':800})
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth+1')
        assert not errors, errors
        assert not failures, failures
        browser.close()
    print('Browser: assignments, distinct markers, metric switching, iteration and dataset switching passed')
finally:
    server.shutdown()
