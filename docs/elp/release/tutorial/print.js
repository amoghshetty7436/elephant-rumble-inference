const { chromium } = require('playwright');
const path = require('path');
const FOOT = l => `<div style="font-size:8px;width:100%;text-align:center;color:#777;font-family:Liberation Sans,Arial">${l} &middot; <span class="pageNumber"></span> / <span class="totalPages"></span></div>`;
(async () => {
  const b = await chromium.launch();
  for (const [h, pdf, label] of [["tutorial_en.html", "Tutorial - English.pdf", "Elephant Rumble Detector - Tutorial"],
                                 ["tutorial_fr.html", "Tutoriel - Francais.pdf", "Détecteur de grondements d'éléphants - Tutoriel"]]) {
    const pg = await b.newPage();
    await pg.goto("file://" + path.join(__dirname, h));
    await pg.waitForLoadState("networkidle");
    await pg.pdf({ path: path.join(__dirname, pdf), format: "A4", printBackground: true, displayHeaderFooter: true,
      headerTemplate: "<div></div>", footerTemplate: FOOT(label),
      margin: { top: "16mm", bottom: "18mm", left: "16mm", right: "16mm" } });
    console.log("wrote", pdf);
  }
  await b.close();
})();
