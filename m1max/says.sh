#!/bin/sh
# says.sh: WHAT A DOCUMENT, A WEB PAGE OR A PICTURE SAYS, AS TEXT ('read' and the first look of hands.c). DOC names it, HANDS is the agent's own directory.
# Everything here comes with macOS; pdftotext is used where it is installed, because it keeps the columns.
here=${0%/*}
f=$DOC
name=$(printf %s "$DOC" | tr A-Z a-z)
case "$DOC" in http://*|https://*)
    f=$HANDS/page
    k=$(curl -sSL --compressed --max-time 30 -A 'Mozilla/5.0 (Macintosh)' -o "$f" -w '%{http_code} %{content_type}' -- "$DOC" | tr A-Z a-z)
    case "$k" in 000*|'') exit 1;; 2*html*) name=.html;; 2*pdf*) name=.pdf;; 2*image/*) name=.jpg;; 2*wordprocessing*) name=.docx;; 2*spreadsheet*) name=.xlsx;; 2*) name=.txt;; *) echo "The server answers $k"; exit 0;; esac;;
esac
case "$name" in
    *.html)
        case "$k" in *utf-8*) set -- -inputencoding UTF-8;; *) set --;; esac
        textutil -noload -convert txt -format html "$@" -encoding UTF-8 -stdout "$f" | sed '/^[[:space:]]*$/d';;
    *.docx|*.doc|*.rtf|*.odt) textutil -convert txt -stdout -- "$f";;
    *.xlsx) python3 -I "$here/sheet.py" "$f";;
    *.pdf)
        { pdftotext -layout -- "$f" - || DOC=$f osascript -l JavaScript -e 'ObjC.import("PDFKit"); $.PDFDocument.alloc.initWithURL($.NSURL.fileURLWithPath($.NSProcessInfo.processInfo.environment.objectForKey("DOC"))).string.js'; } > "$HANDS/text" 2>/dev/null
        if grep -q '[[:alnum:]]' "$HANDS/text"; then cat "$HANDS/text"; else DOC=$f KIND=pdf osascript -l JavaScript "$here/look.js"; fi;;
    *.txt) cat "$f";;
    *) sips -s format jpeg -Z 2600 "$f" --out "$HANDS/page.jpg" >/dev/null && DOC=$f osascript -l JavaScript "$here/look.js";;
esac
