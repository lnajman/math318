/* Optional rendered checks. Requires Playwright and a Chromium installation.
 * Start a server rooted at _site, then run node scripts/check_browser.cjs.
 * BASE_URL and CHROME_BIN can override the local defaults.
 */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require('playwright');

const root = path.resolve(__dirname, '..');
const output = path.join(root, 'output');
const base = process.env.BASE_URL || 'http://127.0.0.1:8765';
const pages = ['', 'pilot/', 'pilot/companion.html', 'pilot/lab.html',
               'pilot/practice.html', 'pilot/ai-review.html', 'resources.html',
               'resampling/', 'resampling/cross-validation.html', 'resampling/bootstrap.html',
               'resampling/pre-validation.html', 'resampling/permutation.html',
               'resampling/labs.html', 'resampling/practice.html',
               'model-selection/', 'model-selection/subset-selection.html', 'model-selection/criteria.html', 'model-selection/ridge.html', 'model-selection/lasso.html', 'model-selection/dimension-reduction.html', 'model-selection/labs.html', 'model-selection/practice.html',
               'nonlinearity/', 'nonlinearity/polynomials.html', 'nonlinearity/steps-bases.html', 'nonlinearity/splines.html', 'nonlinearity/smoothing-splines.html', 'nonlinearity/local-regression.html', 'nonlinearity/additive-models.html', 'nonlinearity/labs.html', 'nonlinearity/practice.html', 'lecture-slides.html'];

const early=JSON.parse(fs.readFileSync(path.join(root,'content/early-chapters.json'),'utf8'));
for(const c of early){for(const file of ['index',...c.reading_pages.map(p=>p.file),'practice'])pages.push(c.slug+'/'+file+'.html');}
pages.push('teaching-map.html','foundations/labs.html','notation.html','syllabus.html','weekly-plan.html','trees/index.html','trees/trees.html','trees/ensembles.html','trees/bart.html','trees/labs.html','trees/practice.html');
pages.push('svm/index.html','svm/margins.html','svm/kernels.html','svm/evaluation.html','svm/labs.html','svm/practice.html');
pages.push('unsupervised/index.html','unsupervised/pca.html','unsupervised/clustering.html','unsupervised/completion.html','unsupervised/labs.html','unsupervised/practice.html');
pages.push('multiple-testing/index.html','multiple-testing/familywise.html','multiple-testing/discovery.html','multiple-testing/permutation.html','multiple-testing/labs.html','multiple-testing/practice.html');

(async () => {
  fs.mkdirSync(output, { recursive: true });
  const executablePath = process.env.CHROME_BIN ||
    (process.platform === 'darwin' && fs.existsSync('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome')
      ? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome' : undefined);
  const browser = await chromium.launch({ headless: true, executablePath });
  const context = await browser.newContext({ viewport: { width: 1440, height: 1000 } });
  // No external requests are allowed. Equations and the explorer must work
  // with only the files served from the local student build.
  const externalRequests = [];
  await context.route('**/*', route => {
    const url = route.request().url();
    if (/^https?:/.test(url) && !url.startsWith(base + '/')) {
      externalRequests.push(url);
      return route.abort();
    }
    return route.continue();
  });
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push({url:page.url(),message:error.message,stack:error.stack}));
  const observations = [];
  for (const width of [1440, 390]) {
    await page.setViewportSize({ width, height: width === 390 ? 844 : 1000 });
    for (const entry of pages) {
      const response = await page.goto(`${base}/${entry}`, { waitUntil: 'networkidle' });
      assert.equal(response.status(), 200, entry);
      await page.waitForFunction(() => {
        const math=document.querySelector('.katex-mathml');
        return !math || getComputedStyle(math).position==='absolute';
      });
      await page.evaluate(()=>document.fonts.ready);
      await page.evaluate(async()=>{const images=[...document.querySelectorAll('main img')];for(const image of images)image.loading='eager';await Promise.all(images.map(image=>image.decode().catch(()=>{})));await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));});

      await page.waitForFunction(()=>[...document.querySelectorAll('main img')].every(image=>image.complete&&image.naturalWidth>0));
      const measured = await page.evaluate(() => ({
        viewport: window.innerWidth,
        content: document.documentElement.scrollWidth,
        brokenImages: [...document.querySelectorAll('main img')].filter(x => !x.complete || x.naturalWidth === 0).length,
        openReveals: document.querySelectorAll('details[open]').length,
        mathErrors: document.querySelectorAll('.katex-error').length,
      }));
      assert.ok(measured.content <= measured.viewport + 1, `Page overflow at ${width}: ${entry}`);
      assert.equal(measured.brokenImages, 0, entry);
      assert.equal(measured.openReveals, 0, entry);
      assert.equal(measured.mathErrors, 0, entry);
      if (entry === 'pilot/companion.html') assert.ok(await page.locator('.katex').count() >= 10);
      if (/resampling\/(cross-validation|bootstrap|pre-validation|permutation)\.html/.test(entry)) {
        assert.ok(await page.locator('.katex').count() > 0, `No rendered equations: ${entry}`);
      }
      observations.push({ page: entry || 'index.html', width, ...measured });
      if (/model-selection\/(subset-selection|criteria|ridge|lasso|dimension-reduction)\.html/.test(entry)) assert.ok(await page.locator('.katex').count() > 0, entry);
      if (entry === 'model-selection/' || entry === 'model-selection/dimension-reduction.html') {
        const basename = entry === 'model-selection/' ? 'model-selection-route' : 'dimension-reduction';
        await page.screenshot({ path: path.join(output, `${basename}-${width}.png`), fullPage: true });
      }
      if (/nonlinearity\/(polynomials|steps-bases|splines|smoothing-splines|local-regression|additive-models)\.html/.test(entry)) assert.ok(await page.locator('.katex').count()>0,entry);
      if (entry==='nonlinearity/smoothing-splines.html' && width===390) {
        const equation=page.locator('#choosing-lambda .katex-display').first();
        assert.ok(await equation.evaluate(el=>el.clientWidth>0 && el.scrollWidth<=el.clientWidth+1),'LOO equation needs horizontal scrolling on mobile');
      }
      if (entry==='nonlinearity/' || entry==='nonlinearity/smoothing-splines.html' || entry==='nonlinearity/additive-models.html') {
        const basename=entry==='nonlinearity/'?'nonlinearity-route':path.basename(entry,'.html');
        await page.screenshot({path:path.join(output,`${basename}-${width}.png`),fullPage:true});
      }
      if (entry === '') await page.screenshot({ path: path.join(output, `home-${width}.png`), fullPage: true });
      if (entry === 'resampling/' || entry === 'resampling/bootstrap.html' || entry === 'resampling/cross-validation.html') {
        const basename = entry === 'resampling/' ? 'resampling-route' : path.basename(entry, '.html');
        await page.screenshot({ path: path.join(output, `${basename}-${width}.png`), fullPage: true });
      }
      if (entry === 'pilot/lab.html') {
        assert.equal(await page.locator('[data-points] circle').count(), 120);
        const slider = page.locator('#degree-slider');
        const oldCurve = await page.locator('[data-curve]').getAttribute('d');
        await slider.focus();
        await slider.press('Home');
        await slider.press('ArrowRight');
        assert.equal(await slider.inputValue(), '2');
        assert.equal(await page.locator('[data-cv-value]').textContent(), '0.3213');
        assert.notEqual(await page.locator('[data-curve]').getAttribute('d'), oldCurve);
        await slider.press('End');
        assert.equal(await slider.inputValue(), '12');
        assert.equal(await page.locator('[data-cv-value]').textContent(), '0.3984');
        await page.locator('[data-model-explorer]').screenshot({ path: path.join(output, `explorer-${width}.png`) });
        const finalReveal = page.locator('details').last();
        await finalReveal.locator('summary').click();
        assert.match(await finalReveal.textContent(), /0\.5064/);
      }
    }
  }
  // Test the collapsed mobile navigation and a real notebook download.
  await page.goto(`${base}/`, { waitUntil: 'networkidle' });
  await page.locator('.navbar-toggler').click();
  await page.locator('#navbarCollapse').waitFor({ state: 'visible' });
  await page.locator('.navbar-nav .dropdown-toggle').filter({ hasText: 'Resampling' }).click();
  await page.getByRole('link', { name: 'Resampling labs', exact: true }).click();
  await page.waitForURL('**/resampling/labs.html');
  const pending = page.waitForEvent('download');
  await page.getByRole('link', { name: 'Download Activity B notebook', exact: true }).click();
  const download = await pending;
  assert.equal(download.suggestedFilename(), 'bootstrap-methods.ipynb');
  assert.equal(await download.failure(), null);
  await page.goto(`${base}/`, { waitUntil: 'networkidle' });
  await page.locator('.navbar-toggler').click();
  await page.locator('.navbar-nav .dropdown-toggle').filter({ hasText: 'Model selection' }).click();
  await page.getByRole('link', { name: 'Model-selection labs', exact: true }).click();
  await page.waitForURL('**/model-selection/labs.html');
  const nextDownload = page.waitForEvent('download');
  await page.getByRole('link', { name: 'Download Activity F notebook', exact: true }).click();
  const componentDownload = await nextDownload;
  assert.equal(componentDownload.suggestedFilename(), 'component-regression.ipynb');
  assert.equal(await componentDownload.failure(), null);
  await page.goto(`${base}/`,{waitUntil:'networkidle'});
  await page.locator('.navbar-toggler').click();
  await page.locator('.navbar-nav .dropdown-toggle').filter({hasText:'Nonlinearity'}).click();
  await page.getByRole('link',{name:'Nonlinearity labs',exact:true}).click();
  await page.waitForURL('**/nonlinearity/labs.html');
  const splinePending=page.waitForEvent('download');
  await page.getByRole('link',{name:'Download Activity H notebook',exact:true}).click();
  const splineDownload=await splinePending;
  assert.equal(splineDownload.suggestedFilename(),'splines-local.ipynb');
  assert.equal(await splineDownload.failure(),null);
  await page.goto(base+'/',{waitUntil:'networkidle'});
  await page.locator('.navbar-toggler').click();
  await page.getByRole('link',{name:'Slides',exact:true}).click();
  await page.waitForURL('**/lecture-slides.html');
  await page.getByRole('link',{name:'Present Chapter 5',exact:true}).click();
  await page.waitForFunction(()=>window.Reveal&&Reveal.isReady());
  await page.keyboard.press('ArrowRight');
  assert.equal(await page.evaluate(()=>Reveal.getIndices().h),1);
  await page.getByRole('link',{name:'Return to course slide decks'}).click();
  await page.waitForURL('**/lecture-slides.html');
  const pdfPending=page.waitForEvent('download');
  await page.getByRole('link',{name:'Download Chapter 7 PDF',exact:true}).click();
  const pdfDownload=await pdfPending;
  assert.equal(pdfDownload.suggestedFilename(),'math318-chapter7-slides.pdf');
  assert.equal(await pdfDownload.failure(),null);
  assert.ok(fs.readFileSync(await pdfDownload.path()).subarray(0,5).toString()==='%PDF-');
  for(const chapter of [1,2,3,4,8,9,12,13]){
    const pending=page.waitForEvent('download');
    await page.getByRole('link',{name:'Download Chapter '+chapter+' PDF',exact:true}).click();
    const file=await pending;assert.equal(await file.failure(),null);
    assert.equal(file.suggestedFilename(),'math318-chapter'+chapter+'-slides.pdf');
    assert.ok(fs.readFileSync(await file.path()).subarray(0,5).toString()==='%PDF-');
  }
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.goto(`${base}/`, { waitUntil: 'networkidle' });
  await page.locator('#quarto-search button').click();
  await page.locator('input.aa-Input').fill('leakage');
  await page.locator('.aa-Item').first().waitFor({ state: 'visible' });
  assert.ok((await page.locator('.aa-Panel').innerText()).toLowerCase().includes('leakage'));
  await page.locator('input.aa-Input').fill('pre-validation');
  await page.locator('.aa-Item').first().waitFor({ state: 'visible' });
  assert.ok((await page.locator('.aa-Panel').innerText()).toLowerCase().includes('pre-validation'));
  await page.locator('input.aa-Input').fill('PLS');
  await page.locator('.aa-Item').first().waitFor({ state: 'visible' });
  assert.ok((await page.locator('.aa-Panel').innerText()).includes('PLS'));
  await page.locator('input.aa-Input').fill('smoothing splines');
  await page.locator('.aa-Item').first().waitFor({state:'visible'});
  assert.ok((await page.locator('.aa-Panel').innerText()).toLowerCase().includes('smoothing'));
  assert.deepEqual(errors, []);
  assert.deepEqual(externalRequests, []);
  fs.writeFileSync(path.join(output, 'browser-checks.json'), JSON.stringify({ observations, errors, externalRequests }, null, 2) + '\n');
  await browser.close();
  console.log(`PASS: ${observations.length} desktop/mobile page views; local equations, keyboard explorer, navigation, and notebook download.`);
  console.log('PASS: no page errors, external asset requests, broken images, or page overflow.');
})().catch(error => { console.error(error); process.exit(1); });

