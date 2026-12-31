/* Inspect every lecture slide, check layout/navigation, and optionally print PDFs.
 * Requires a server rooted at _site and the same Playwright setup as check_browser.
 */
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {chromium}=require('playwright');
const root=path.resolve(__dirname,'..'),base=process.env.BASE_URL||'http://127.0.0.1:8765';
const output=path.join(root,'output/slides-review');fs.mkdirSync(output,{recursive:true});
const decks=JSON.parse(fs.readFileSync(path.join(root,'slides/coverage.json'),'utf8'));
const chapterArg=process.argv.find(arg=>arg.startsWith('--chapter='));
const manifest=chapterArg?decks.filter(deck=>String(deck.chapter)===chapterArg.split('=')[1]):decks;
assert.ok(manifest.length,'Select an existing chapter.');
(async()=>{
  const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'});
  const context=await browser.newContext({viewport:{width:1440,height:900}});
  const external=[],errors=[],badResponses=[];
  await context.route('**/*',route=>{
    const url=route.request().url();
    if(/^https?:/.test(url)&&!url.startsWith(base+'/')){external.push(url);return route.abort();}
    return route.continue();
  });
  const page=await context.newPage();
  page.on('pageerror',e=>errors.push({url:page.url(),message:e.message}));
  page.on('requestfailed',r=>console.log('Request failed:',r.url(),r.failure()));
  page.on('response',r=>{if(r.status()>=400)badResponses.push({url:r.url(),status:r.status()});});
  const observations=[],failures=[];
  for(const deck of manifest){
    await page.goto(base+'/slides/chapter'+deck.chapter+'.html',{waitUntil:'networkidle'});
    await page.waitForFunction(()=>window.Reveal&&Reveal.isReady());
    await page.waitForFunction(()=>{const m=document.querySelector('.katex-mathml');return !m||getComputedStyle(m).position==='absolute';}).catch(async error=>{console.log('Math-load diagnostic:',await page.evaluate(()=>{const m=document.querySelector('.katex-mathml');return {url:location.href,math:m&&m.outerHTML.slice(0,100),position:m&&getComputedStyle(m).position,sheets:[...document.styleSheets].map(s=>s.href)};}));throw error;});
    await page.evaluate(()=>document.fonts.ready);
    assert.equal(await page.evaluate(()=>Reveal.getTotalSlides()),deck.slide_count);
    for(let i=0;i<deck.slide_count;i++){
      await page.evaluate(n=>Reveal.slide(n),i);
      await page.evaluate(async()=>{const images=[...Reveal.getCurrentSlide().querySelectorAll('img')];for(const image of images){image.loading='eager';if(!image.getAttribute('src')&&image.dataset.src)image.src=image.dataset.src;}await Promise.all(images.map(image=>image.decode().catch(()=>{})));});
      await page.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve))));
      const measured=await page.evaluate(()=>{
        const slide=Reveal.getCurrentSlide(),rect=slide.getBoundingClientRect();
        const source=slide.querySelector('.source-line');
        const bodyLimit=source?source.getBoundingClientRect().top-16:rect.bottom-34;
        const issues=[];
        for(const el of slide.querySelectorAll('h2,p,li,table,figure,.katex-display')){
          if(el.closest('.notes')||el.classList.contains('source-line')||!el.getClientRects().length)continue;
          const r=el.getBoundingClientRect();
          if(r.left<rect.left-3||r.right>rect.right+3||r.bottom>Math.min(rect.bottom-34,bodyLimit))
            issues.push({tag:el.tagName,text:el.textContent.trim().slice(0,85),left:Math.round(r.left-rect.left),right:Math.round(r.right-rect.right),bottom:Math.round(r.bottom-rect.bottom)});
          if(el.classList.contains('katex-display')&&el.scrollWidth>el.clientWidth+3)
            issues.push({tag:'MATH',text:el.textContent.trim().slice(0,60),horizontalOverflow:el.scrollWidth-el.clientWidth});
        }
        const title=slide.querySelector('h2');
        if(title&&title.getBoundingClientRect().height>parseFloat(getComputedStyle(title).lineHeight)*1.5)
          issues.push({tag:'TITLE',text:title.textContent,wrapped:true});
        return {id:slide.id,title:(slide.querySelector('h1,h2')||{}).textContent||'',issues,
          brokenImages:[...slide.querySelectorAll('img')].filter(x=>!x.complete||x.naturalWidth===0).length,
          mathErrors:slide.querySelectorAll('.katex-error').length};
      });
      observations.push({chapter:deck.chapter,slide:i+1,...measured});
      if(measured.issues.length||measured.brokenImages||measured.mathErrors)failures.push(observations.at(-1));
      await page.screenshot({path:path.join(output,'chapter'+deck.chapter+'-'+String(i+1).padStart(3,'0')+'.png')});
    }
    // Real keyboard navigation, including the title and final slide.
    await page.keyboard.press('Home');assert.equal(await page.evaluate(()=>Reveal.getIndices().h),0);
    await page.keyboard.press('ArrowRight');assert.equal(await page.evaluate(()=>Reveal.getIndices().h),1);
    await page.keyboard.press('End');assert.equal(await page.evaluate(()=>Reveal.getIndices().h),deck.slide_count-1);
    console.log('Chapter '+deck.chapter+': inspected '+deck.slide_count+' slides.');
    if(process.argv.includes('--export-pdf')&&!failures.some(f=>f.chapter===deck.chapter)){
      const pdfPages = await page.evaluate(() => {
        const slides = Reveal.getSlides();
        if (!Reveal.getConfig().pdfSeparateFragments) return slides.length;
        return slides.reduce((count, slide) => {
          const groups = new Set([...slide.querySelectorAll('.fragment')].map(
            fragment => fragment.dataset.fragmentIndex ?? fragment
          ));
          return count + groups.size;
        }, slides.length);
      });
      await page.goto(base+'/slides/chapter'+deck.chapter+'.html?print-pdf',{waitUntil:'networkidle'});
      await page.waitForFunction(n=>document.querySelectorAll('.pdf-page').length===n,pdfPages);
      await page.evaluate(async()=>{for(const image of document.images){image.loading='eager';if(!image.getAttribute('src')&&image.dataset.src)image.src=image.dataset.src;} await Promise.all([...document.images].map(image=>image.decode().catch(()=>{})));});
      await page.waitForFunction(()=>[...document.images].every(img=>img.complete&&img.naturalWidth>0));
      await page.evaluate(()=>document.fonts.ready);
      await page.emulateMedia({media:'print'});
      await page.evaluate(servedBase => {
        const source = new URL(servedBase + '/');
        const published = 'https://lnajman.github.io/math318/';
        for (const link of document.querySelectorAll('a[href]')) {
          const url = new URL(link.href);
          if (url.origin !== source.origin || url.pathname === location.pathname) continue;
          const relative = url.pathname.startsWith(source.pathname)
            ? url.pathname.slice(source.pathname.length)
            : url.pathname.slice(1);
          link.href = new URL(relative + url.search + url.hash, published).href;
        }
      }, base.replace(/\/$/, ''));
      const printIssues=await page.evaluate(()=>[...document.querySelectorAll('.source-line')].flatMap(footer=>{
        const rect=footer.getBoundingClientRect(),wrapper=footer.closest('.pdf-page').getBoundingClientRect();
        return rect.bottom>wrapper.bottom-4||rect.top<wrapper.top ? [footer.closest('section').id] : [];
      }));
      assert.deepEqual(printIssues,[],'Source footers must remain within PDF pages.');
      const destination=path.join(root,'downloads','chapter'+deck.chapter+'-slides.pdf');
      fs.mkdirSync(path.dirname(destination),{recursive:true});
      await page.pdf({path:destination,printBackground:true,preferCSSPageSize:true,displayHeaderFooter:false});
      fs.mkdirSync(path.join(root,'_site/downloads'),{recursive:true});
      fs.copyFileSync(destination,path.join(root,'_site/downloads',path.basename(destination)));
      await page.emulateMedia({media:null});
      console.log('Printed '+path.basename(destination)+' with '+pdfPages+' pages.');
    }
  }
  fs.writeFileSync(path.join(output,chapterArg?'layout-chapter'+manifest[0].chapter+'.json':'layout.json'),JSON.stringify({observations,failures,errors,external,badResponses},null,2)+'\n');
  await browser.close();
  if(failures.length||errors.length||external.length||badResponses.length){
    console.log(JSON.stringify({layoutFailures:failures.length,firstFailures:failures.slice(0,18),errors,external,badResponses},null,2));
    process.exitCode=1;
  }else console.log('PASS: '+observations.length+' slides, visible math/images, keyboard navigation, local runtime, and layout bounds.');
})().catch(e=>{console.error(e);process.exit(1)});
