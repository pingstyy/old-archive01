import puppeteer from "puppeteer";
import fs from "fs";

async function divsToSinglePdf(url: string, selector: string, outputPath: string) {
  const browser = await puppeteer.launch({ headless: true });
  const page = await browser.newPage();

  await page.goto(url, { waitUntil: "networkidle0" });

  // Get bounding boxes of all elements matching the selector
  const boxes = await page.$$eval(selector, (elements) =>
    elements.map((el) => {
      const r = el.getBoundingClientRect();
      return { x: r.x, y: r.y, width: r.width, height: r.height };
    })
  );

  // Sort by vertical order just in case
  boxes.sort((a, b) => a.y - b.y);

  // Calculate required full height
  const totalHeight = boxes.reduce((sum, b) => sum + b.height, 0);

  // Create a full-page screenshot with custom clip areas
  const pdfBuffer = await page.pdf({
    path: outputPath,
    printBackground: true,
    width: `${boxes[0]!.width}px`,
    height: `${totalHeight}px`,
    pageRanges: "1",
  });

  await browser.close();
  console.log("PDF saved:", outputPath);
}

divsToSinglePdf("https://soadu.app.box.com/s/if9t6rbihhl79rs688isg70h2ro33kc7", ".canvasWrapper", "combined.pdf");
