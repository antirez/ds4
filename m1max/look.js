// look.js: WHAT IS WRITTEN ON A PICTURE OR A SCANNED PDF ('read' of hands.c). DOC names it; a picture lies as page.jpg in HANDS (sips has made it large and flat). The system's own text recognition; words on one height are one line. What a picture shows it cannot say, and it says so.
ObjC.import("Vision"); ObjC.import("PDFKit"); ObjC.import("AppKit");
var env = $.NSProcessInfo.processInfo.environment, doc = env.objectForKey("DOC").js, out = [];
function written(h) {
    var r = $.VNRecognizeTextRequest.alloc.init, rows = [];
    r.recognitionLevel = 0; r.usesLanguageCorrection = true; r.automaticallyDetectsLanguage = true; h.performRequestsError($([r]), $());
    (r.results.js || []).map(function (o) { var b = o.boundingBox; return {x: b.origin.x, y: b.origin.y + b.size.height / 2, h: b.size.height, t: o.topCandidates(1).js[0].string.js}; })
        .sort(function (a, b) { return b.y - a.y; }).forEach(function (w) { var l = rows[rows.length - 1]; if (l && Math.abs(l[0].y - w.y) < .5 * Math.min(l[0].h, w.h)) l.push(w); else rows.push([w]); });
    return rows.map(function (l) { return l.sort(function (a, b) { return a.x - b.x; }).map(function (w) { return w.t; }).join("   "); }).join("\n");
}
if (env.objectForKey("KIND").js === "pdf") {
    var pdf = $.PDFDocument.alloc.initWithURL($.NSURL.fileURLWithPath(doc)), n = pdf.pageCount;
    for (var p = 0; p < Math.min(n, 12); p++) { var t = written($.VNImageRequestHandler.alloc.initWithDataOptions(pdf.pageAtIndex(p).thumbnailOfSizeForBox($.NSMakeSize(2000, 2800), 0).TIFFRepresentation, $.NSDictionary.dictionary)); if (t) out.push("[page " + (p + 1) + " of " + n + ", a scan: as far as it can be read]\n" + t); }
} else {
    var t = written($.VNImageRequestHandler.alloc.initWithURLOptions($.NSURL.fileURLWithPath(env.objectForKey("HANDS").js + "/page.jpg"), $.NSDictionary.dictionary)), i = $.NSImageRep.imageRepWithContentsOfFile(doc);
    out.push("[a picture, " + i.pixelsWide + " x " + i.pixelsHigh + (t ? "; what is written on it, as far as it can be read. What else it shows cannot be seen from here]\n" + t : "; nothing is written on it. What it shows cannot be seen from here]"));
}
out.join("\n");
