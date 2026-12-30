/* Walk the three prepared rehearsal routes without claiming classroom timing. */
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {chromium}=require('playwright');
const root=path.resolve(__dirname,'..'),base=process.env.BASE_URL||'http://127.0.0.1:8765';
const review=JSON.parse(fs.readFileSync(path.join(root,'instructor/course-coherence-checks.json'),'utf8'));
const decks=JSON.parse(fs.readFileSync(path.join(root,'slides/coverage.json'),'utf8'));
const blocks=JSON.parse(fs.readFileSync(path.join(root,'scripts/teaching-blocks.json'),'utf8'));
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'});
 const context=await browser.newContext({viewport:{width:1440,height:900}});const external=[],errors=[],responses=[];
 await context.route('**/*',route=>{const u=route.request().url();if(/^https?:/.test(u)&&!u.startsWith(base+'/')){external.push(u);return route.abort();}return route.continue();});
 const page=await context.newPage();page.on('pageerror',e=>errors.push(e.message));page.on('response',r=>{if(r.status()>=400)responses.push(r.url());});
 const output=path.join(root,'output/teaching-rehearsal');fs.mkdirSync(output,{recursive:true});const observations=[];
 await page.goto(base+'/teaching-map.html',{waitUntil:'networkidle'});
 assert.equal(await page.locator('section[id^="block-"]').count(),blocks.length);
 assert.ok(await page.locator('#block-4f').count());
 const qda=page.locator('a[href$="classification/discriminant.html#topic-c08"]');assert.equal(await qda.count(),1);
 await qda.click();await page.waitForURL('**/classification/discriminant.html#topic-c08');
 assert.equal(await page.locator('#topic-c08').count(),1);
 for(const [name,ranges] of Object.entries(review.rehearsal_routes)){
  for(const range of ranges){
   const b=blocks.find(b=>b.id===range.block);const deck=decks.find(d=>d.chapter===b.chapter);
   await page.goto(base+'/teaching-map.html#block-'+b.id.toLowerCase(),{waitUntil:'networkidle'});
   const startLink=page.locator('a[href$="slides/chapter'+b.chapter+'.html#/'+b.start+'"]');
   // The overview row and block detail both link to the same start.
   await startLink.last().click();await page.waitForFunction(()=>window.Reveal&&Reveal.isReady());
   await page.waitForFunction(id=>Reveal.getCurrentSlide().id===id,b.start);
   await page.evaluate(()=>document.fonts.ready);
   const note=await page.locator('#'+b.start+' aside.notes').textContent();
   assert.ok(note.includes('Teaching block '+b.id));
   for(const prior of b.recall||[])assert.ok(note.includes(prior));
   for(let n=range.start_slide;n<=range.end_slide;n++){
    const s=deck.slides.find(s=>s.slide===n);await page.evaluate(i=>Reveal.slide(i),n-1);
    await page.evaluate(async()=>{const images=[...Reveal.getCurrentSlide().querySelectorAll('img')];for(const image of images){image.loading='eager';if(!image.getAttribute('src')&&image.dataset.src)image.src=image.dataset.src;}await Promise.all(images.map(i=>i.decode().catch(()=>{})));});
    await page.waitForFunction(()=>[...Reveal.getCurrentSlide().querySelectorAll('img')].every(i=>i.complete&&i.naturalWidth>0));
    await page.waitForFunction(()=>[...Reveal.getCurrentSlide().querySelectorAll('.math')].every(m=>m.querySelector('.katex')||m.querySelector('.katex-error')));
    assert.equal(await page.evaluate(()=>Reveal.getCurrentSlide().id),s.id);
    assert.equal(await page.locator('#'+s.id+' .katex-error').count(),0);
    observations.push({route:name,block:b.id,chapter:b.chapter,slide:n,id:s.id});
    if([b.start,b.end,'model-families','case-control-odds','natural-df'].includes(s.id))await page.screenshot({path:path.join(output,b.id+'-'+s.id+'.png')});
   }
   const last=deck.slides.find(s=>s.slide===range.end_slide);const next=deck.slides.find(s=>s.slide===range.end_slide+1);
   assert.ok((await page.locator('#'+last.id+' aside.notes').textContent()).includes('Suggested stopping point'));
   if(next){await page.keyboard.press('ArrowRight');assert.equal(await page.evaluate(()=>Reveal.getCurrentSlide().id),next.id);}
  }
 }
 for(const width of [1440,390]){
  await page.setViewportSize({width,height:width===390?844:1000});
  await page.goto(base+'/notation.html',{waitUntil:'networkidle'});await page.evaluate(()=>document.fonts.ready);
  assert.equal(await page.locator('.katex-error').count(),0);
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
  await page.screenshot({path:path.join(output,'notation-'+width+'.png'),fullPage:true});
 }
 assert.equal(observations.length,44);assert.deepEqual(errors,[]);assert.deepEqual(responses,[]);assert.deepEqual(external,[]);
 const report={routes:3,blocks:5,slides_visited:44,recall_and_stop_resume_links:true,notation_desktop_mobile:true,errors,external,responses,classroom_timing_measured:false,observations};
 fs.writeFileSync(path.join(root,'instructor/teaching-rehearsal-checks.json'),JSON.stringify(report,null,2)+'\n');await browser.close();
 console.log('PASS: 3 technical rehearsals, 5 blocks, 44 slides, recall/stop/resume links, notation desktop/mobile. No classroom timing claimed.');
})().catch(e=>{console.error(e);process.exit(1)});
