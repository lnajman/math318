const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {chromium}=require('playwright');
const root=path.resolve(__dirname,'..'),base=process.env.BASE_URL||'http://127.0.0.1:8765';
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'});
 const context=await browser.newContext({viewport:{width:1440,height:1000}}),page=await context.newPage();
 const errors=[],external=[];page.on('pageerror',e=>errors.push(e.message));
 await context.route('**/*',route=>{const u=route.request().url();if(/^https?:/.test(u)&&!u.startsWith(base+'/')){external.push(u);return route.abort();}return route.continue();});
 const out=path.join(root,'output/syllabus-review');fs.mkdirSync(out,{recursive:true});const views=[];
 for(const width of [1440,390]){
  await page.setViewportSize({width,height:width===390?844:1000});
  await page.goto(base+'/',{waitUntil:'networkidle'});
  if(width===390)await page.locator('.navbar-toggler').click();
  await page.locator('.navbar').getByRole('link',{name:'Syllabus',exact:true}).click();
  await page.waitForURL('**/syllabus.html');await page.evaluate(()=>document.fonts.ready);
  await page.waitForFunction(()=>[...document.querySelectorAll('.syllabus-letterhead img')].every(i=>i.complete&&i.naturalWidth>0));
  assert.equal(await page.locator('.syllabus-sheet').count(),6);assert.equal(await page.locator('.syllabus-table').count(),7);
  assert.equal(await page.locator('#title-block-header').isVisible(),false);
  const view=await page.evaluate(()=>({width:innerWidth,content:document.documentElement.scrollWidth,
   hiddenText:[...document.querySelectorAll('.syllabus-text')].filter(e=>e.textContent.trim()&&(!e.getClientRects().length||getComputedStyle(e).visibility==='hidden')).length,
   brokenImages:[...document.querySelectorAll('#official-syllabus-document img')].filter(i=>!i.complete||!i.naturalWidth).length}));
  assert.ok(view.content<=view.width+1);assert.equal(view.hiddenText,0);assert.equal(view.brokenImages,0);views.push(view);
  await page.screenshot({path:path.join(out,'syllabus-'+width+'.png')});
  const tables=page.locator('.syllabus-table-scroll');
  for(let n=0;n<7;n++){
   const box=tables.nth(n);assert.equal(await box.getAttribute('tabindex'),'0');
   await box.scrollIntoViewIfNeeded();
   if(width===390){
    const dimensions=await box.evaluate(e=>({w:e.clientWidth,scroll:e.scrollWidth}));assert.ok(dimensions.scroll>dimensions.w);
    await box.evaluate(e=>e.scrollLeft=0);await box.focus();await page.keyboard.press('ArrowRight');await page.waitForFunction(e=>e.scrollLeft>0,await box.elementHandle());
   }else await box.screenshot({path:path.join(out,'table-'+(n+1)+'.png')});
  }
  if(width===1440){for(let n=1;n<=6;n++)await page.locator('#syllabus-page-'+n).screenshot({path:path.join(out,'page-'+n+'.png')});}
 }
 const pending=page.waitForEvent('download');await page.getByRole('link',{name:'Download original PDF',exact:true}).click();const download=await pending;
 assert.equal(await download.failure(),null);assert.equal(download.suggestedFilename(),'MATH318_UCC Oct 2026.pdf');
 assert.deepEqual(fs.readFileSync(await download.path()),fs.readFileSync(path.join(root,'downloads/math318-official-syllabus-ucc-oct-2026.pdf')));
 assert.deepEqual(errors,[]);assert.deepEqual(external,[]);
 fs.writeFileSync(path.join(root,'instructor/syllabus-browser-checks.json'),JSON.stringify({views,pages:6,tables:7,download_matches_original:true,errors,external},null,2)+'\n');
 await browser.close();console.log('PASS: six-page HTML syllabus, desktop/mobile navigation, visible text/logo, seven keyboard-scrollable tables, and exact PDF download.');
})().catch(e=>{console.error(e);process.exit(1)});
