import fs from "node:fs/promises";
import path from "node:path";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const root = process.cwd();
const outputDir = path.join(root, "outputs", "linkedin-training-curve");
const outputPath = path.join(outputDir, "chess_ml_training_metrics.xlsx");
const logPath = path.join(root, "logs", "train-epoch1-2.log");

const colors = {
  dark: "#183437",
  teal: "#177D71",
  mint: "#DFF2EC",
  cream: "#F7F4ED",
  gold: "#E2C477",
  paleGold: "#F6EEDC",
  ink: "#203538",
  muted: "#5E7474",
  grid: "#D8E1DE",
  white: "#FFFFFF",
};

// PowerShell wrote this captured training log as UTF-16LE.
const log = await fs.readFile(logPath, "utf16le");
const checkpoints = [...log.matchAll(/checkpoint at step (\d+): val top1 ([\d.]+)%/g)].map((match) => ({
  step: Number(match[1]),
  top1: Number(match[2]) / 100,
  source: "Quick validation checkpoint",
}));

const curve = [
  { step: 9570, top1: 0.462, source: "Epoch 1 full validation" },
  ...checkpoints,
  { step: 26500, top1: 0.482, source: "Epoch 2 full validation" },
];

const workbook = Workbook.create();
const training = workbook.worksheets.add("Training curve");
const behavior = workbook.worksheets.add("Model behavior");
const summary = workbook.worksheets.add("Summary");

for (const sheet of [training, behavior, summary]) {
  sheet.showGridLines = false;
  sheet.tabColor = colors.teal;
}

function title(sheet, heading, subtitle) {
  sheet.getRange("A1:N1").merge();
  sheet.getRange("A1").values = [[heading]];
  sheet.getRange("A1").format = {
    font: { name: "Arial", size: 18, bold: true, color: colors.ink },
    verticalAlignment: "center",
  };
  sheet.getRange("A1:N1").format.rowHeightPx = 34;
  sheet.getRange("A2:N2").merge();
  sheet.getRange("A2").values = [[subtitle]];
  sheet.getRange("A2").format = {
    font: { name: "Arial", size: 10, italic: true, color: colors.muted },
    verticalAlignment: "center",
  };
  sheet.getRange("A2:N2").format.rowHeightPx = 22;
  sheet.getRange("A3:N3").format.fill = colors.dark;
  sheet.getRange("A3:N3").format.rowHeightPx = 3;
}

title(training, "Chess ML training curve", "Validation move agreement from the 2400+ bullet checkpoint run. Source: local training log.");
training.getRange("A5:C5").values = [["Global step", "Validation top-1", "Validation source"]];
training.getRange(`A6:C${5 + curve.length}`).values = curve.map((row) => [row.step, row.top1, row.source]);
training.getRange("A5:C5").format = {
  fill: colors.dark,
  font: { name: "Arial", size: 10, bold: true, color: colors.white },
  horizontalAlignment: "center",
  verticalAlignment: "center",
};
training.getRange(`A6:C${5 + curve.length}`).format = { font: { name: "Arial", size: 10, color: colors.ink } };
training.getRange(`B6:B${5 + curve.length}`).format.numberFormat = "0.0%";
training.getRange(`A5:C${5 + curve.length}`).format.borders = { preset: "outside", style: "thin", color: colors.grid };
training.getRange(`A6:C${5 + curve.length}`).format.borders = { insideHorizontal: { style: "thin", color: colors.grid } };
training.getRange("A:A").format.columnWidthPx = 110;
training.getRange("B:B").format.columnWidthPx = 125;
training.getRange("C:C").format.columnWidthPx = 220;
training.freezePanes.freezeRows(5);

const line = training.charts.add("line", training.getRange(`A5:B${5 + curve.length}`));
line.title = "Validation move agreement";
line.titleTextStyle.fontSize = 14;
line.titleTextStyle.typeface = "Arial";
line.hasLegend = false;
line.xAxis = { axisType: "textAxis", title: { text: "Global training step" }, textStyle: { typeface: "Arial", fontSize: 10 } };
line.yAxis = { title: { text: "Exact move agreement" }, numberFormatCode: "0%", numberFormatSourceLinked: false, textStyle: { typeface: "Arial", fontSize: 10 } };
line.series.items[0].fill = colors.teal;
line.setPosition("E5", "N25");

training.getRange("A48:C48").merge();
training.getRange("A48").values = [["Reading the chart"]];
training.getRange("A48").format = { font: { name: "Arial", size: 11, bold: true, color: colors.ink } };
training.getRange("A49:C51").merge();
training.getRange("A49").values = [["Top-1 is the share of held-out positions where the model's most likely move exactly matches the human move in the training source. It measures imitation, not direct playing strength."]];
training.getRange("A49").format = { font: { name: "Arial", size: 10, color: colors.muted }, wrapText: true, verticalAlignment: "top" };
training.getRange("A49:C51").format.fill = colors.cream;

title(behavior, "What the checkpoint learned", "Move distributions and tactical checks from tools/inspect_net.py using the final epoch-2 checkpoint.");
behavior.getRange("A5:C5").values = [["Starting position", "Probability", "Rank"]];
behavior.getRange("A6:C10").values = [["e4", 36, 1], ["d4", 29, 2], ["Nf3", 13, 3], ["c4", 6, 4], ["b3", 5, 5]];
behavior.getRange("E5:G5").values = [["After 1.e4", "Probability", "Rank"]];
behavior.getRange("E6:G10").values = [["...c5", 28, 1], ["...e5", 14, 2], ["...e6", 13, 3], ["...c6", 12, 4], ["...d5", 10, 5]];
for (const range of ["A5:C5", "E5:G5", "A13:D13", "I5:J5"]) {
  behavior.getRange(range).format = { fill: colors.dark, font: { name: "Arial", size: 10, bold: true, color: colors.white }, horizontalAlignment: "center" };
}
for (const range of ["A6:C10", "E6:G10", "A14:D17", "I6:J9"]) {
  behavior.getRange(range).format = { font: { name: "Arial", size: 10, color: colors.ink } };
  behavior.getRange(range).format.borders = { preset: "outside", style: "thin", color: colors.grid };
}
behavior.getRange("B6:B10").format.numberFormat = "0\"%\"";
behavior.getRange("F6:F10").format.numberFormat = "0\"%\"";
behavior.getRange("A13:D13").values = [["Tactical test", "Expected move", "Top choice", "Model probability"]];
behavior.getRange("A14:D17").values = [
  ["Free queen", "Qxd5", "Qxd5", 0.53],
  ["Free rook", "Bxh8", "Bxh8", 0.81],
  ["Mate in one", "Ra8#", "Ra8#", 0.18],
  ["Must recapture", "exd5", "exd5", 0.69],
];
behavior.getRange("D14:D17").format.numberFormat = "0%";
behavior.getRange("I5:J5").values = [["Search vs raw policy", "Result"]];
behavior.getRange("I6:J9").values = [["Move budget", "600 ms"], ["Match record", "+8 =1 -0"], ["Score", 0.944], ["Games", 9]];
behavior.getRange("J8").format.numberFormat = "0.0%";
behavior.getRange("A:A").format.columnWidthPx = 130;
behavior.getRange("B:B").format.columnWidthPx = 95;
behavior.getRange("C:C").format.columnWidthPx = 70;
behavior.getRange("D:D").format.columnWidthPx = 125;
behavior.getRange("E:E").format.columnWidthPx = 130;
behavior.getRange("F:F").format.columnWidthPx = 95;
behavior.getRange("G:G").format.columnWidthPx = 70;
behavior.getRange("I:I").format.columnWidthPx = 150;
behavior.getRange("J:J").format.columnWidthPx = 100;

const openingChart = behavior.charts.add("bar", behavior.getRange("A5:B10"));
openingChart.title = "Opening moves from the starting position (%)";
openingChart.titleTextStyle.fontSize = 12;
openingChart.titleTextStyle.typeface = "Arial";
openingChart.hasLegend = false;
openingChart.xAxis = { numberFormatCode: "0", numberFormatSourceLinked: false, textStyle: { typeface: "Arial", fontSize: 9 } };
openingChart.series.items[0].fill = colors.teal;
openingChart.setPosition("I13", "N29");

title(summary, "Chess ML checkpoint summary", "Training run: two epochs over 5,000,037 positions from 2400+ rated Lichess bullet games.");
summary.getRange("A5:C5").values = [["Metric", "Epoch 1", "Epoch 2"]];
summary.getRange("A6:C9").values = [
  ["Validation top-1 move agreement", 0.462, 0.482],
  ["Validation policy loss", 1.772, 1.663],
  ["Validation value loss", 0.802, 0.779],
  ["Inference per move (ms)", 5, 5],
];
summary.getRange("A5:C5").format = { fill: colors.dark, font: { name: "Arial", size: 10, bold: true, color: colors.white }, horizontalAlignment: "center" };
summary.getRange("A6:C9").format = { font: { name: "Arial", size: 10, color: colors.ink }, borders: { preset: "outside", style: "thin", color: colors.grid } };
summary.getRange("B6:C6").format.numberFormat = "0.0%";
summary.getRange("A12:B12").values = [["Run details", "Value"]];
summary.getRange("A13:B18").values = [
  ["Architecture", "Policy + value residual CNN"],
  ["Model parameters", 2017498],
  ["Training positions", 5000037],
  ["Rating filter", "Both players 2400+"],
  ["Time control", "Bullet chess (1+1 target)"],
  ["Data source", "Lichess rated games, 2024-01 archive"],
];
summary.getRange("A12:B12").format = { fill: colors.dark, font: { name: "Arial", size: 10, bold: true, color: colors.white }, horizontalAlignment: "center" };
summary.getRange("A13:B18").format = { font: { name: "Arial", size: 10, color: colors.ink }, borders: { preset: "outside", style: "thin", color: colors.grid } };
summary.getRange("B14:B15").format.numberFormat = "#,##0";
summary.getRange("A:A").format.columnWidthPx = 250;
summary.getRange("B:B").format.columnWidthPx = 245;
summary.getRange("C:C").format.columnWidthPx = 100;

for (const sheet of [training, behavior, summary]) {
  sheet.getUsedRange().format.verticalAlignment = "center";
}

await fs.mkdir(outputDir, { recursive: true });
const check = await workbook.inspect({ kind: "table", range: "Training curve!A1:C15", include: "values,formulas", tableMaxRows: 15, tableMaxCols: 3 });
console.log(check.ndjson);
const chartCheck = await workbook.inspect({ kind: "drawing", sheetId: "Training curve", maxChars: 4000 });
console.log(chartCheck.ndjson);
const preview = await workbook.render({ sheetName: "Training curve", range: "A1:N51", scale: 1.2, format: "png" });
await fs.writeFile(path.join(outputDir, "training-curve-preview.png"), new Uint8Array(await preview.arrayBuffer()));
const behaviorPreview = await workbook.render({ sheetName: "Model behavior", range: "A1:N29", scale: 1.2, format: "png" });
await fs.writeFile(path.join(outputDir, "model-behavior-preview.png"), new Uint8Array(await behaviorPreview.arrayBuffer()));
const summaryPreview = await workbook.render({ sheetName: "Summary", range: "A1:N18", scale: 1.2, format: "png" });
await fs.writeFile(path.join(outputDir, "summary-preview.png"), new Uint8Array(await summaryPreview.arrayBuffer()));
const errors = await workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!",
  options: { useRegex: true, maxResults: 100 },
  summary: "formula error scan",
});
console.log(errors.ndjson);
const output = await SpreadsheetFile.exportXlsx(workbook);
await output.save(outputPath);
console.log(`Saved ${outputPath}`);
