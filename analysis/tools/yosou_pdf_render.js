const {chromium}=require('playwright');
(async()=>{const b=await chromium.launch();const p=await b.newPage();
await p.goto('file://'+process.argv[2]+'.html',{waitUntil:'networkidle'});await p.waitForTimeout(1500);
console.log('font',await p.evaluate(()=>document.fonts.check('12px "Noto Sans JP"')));
await p.pdf({path:process.argv[2]+'.pdf',format:'A4',printBackground:true,margin:{top:'11mm',bottom:'12mm',left:'10mm',right:'10mm'},
displayHeaderFooter:true,headerTemplate:'<span></span>',footerTemplate:"<div style='font-size:7pt;width:100%;text-align:center;color:#888'><span class='pageNumber'></span>/<span class='totalPages'></span></div>"});
await b.close();})();
