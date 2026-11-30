const {chromium}=require('playwright');
const fs=require('node:fs');
(async()=>{
 const browser=await chromium.launch({headless:true});
 try{
 fs.mkdirSync('dashboard-screenshots',{recursive:true});
 const page=await browser.newPage({viewport:{width:1440,height:1000},deviceScaleFactor:1});
 const errors=[];page.on('pageerror',e=>errors.push(e.message));
 await page.goto('http://127.0.0.1:18766/',{waitUntil:'domcontentloaded'});
 await page.waitForFunction(()=>document.querySelector('#health').textContent.includes('集群未连接')&&document.querySelector('#local-cpu').textContent!=='—');
 if(await page.locator('#nodes').textContent()!=='—')throw Error('unexpected cluster data');
 await page.screenshot({path:'dashboard-screenshots/desktop-dark.png',fullPage:true});
 await page.locator('#theme').click();
 if(!await page.locator('body').evaluate(e=>e.classList.contains('light')))throw Error('theme failed');
 await page.screenshot({path:'dashboard-screenshots/desktop-light.png',fullPage:true});
 await page.setViewportSize({width:390,height:844});
 await page.locator('#theme').click();
 await page.screenshot({path:'dashboard-screenshots/mobile-dark.png',fullPage:true});
 if(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth))throw Error('mobile horizontal overflow');
 if(errors.length)throw Error(errors.join('; '));
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exit(1)});
