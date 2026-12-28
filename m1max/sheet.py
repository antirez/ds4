"""sheet.py FILE.xlsx: what a spreadsheet says, a line a row, tabs between the cells (hands.c, 'read' and the first look). Values as they were last calculated; days as 2026-12-26."""
import re, sys, zipfile
from datetime import datetime, timedelta
from xml.etree import ElementTree as E
z = zipfile.ZipFile(sys.argv[1])
part = lambda n: E.fromstring(z.read(n)) if n in z.namelist() else E.Element('none')
every = lambda e, t: [x for x in e.iter() if x.tag.split('}')[-1] == t]
text = lambda e: ''.join(t.text or '' for t in every(e, 't'))
WORDS = [text(s) for s in every(part('xl/sharedStrings.xml'), 'si')]
STYLES = part('xl/styles.xml')
FORMS = {n.get('numFmtId'): re.sub(r'"[^"]*"|\[[^]]*\]', '', n.get('formatCode', '')) for n in every(STYLES, 'numFmt')}
DAY = [x.get('numFmtId') in ('14', '15', '16', '17', '22') or bool(re.search('[dy]', FORMS.get(x.get('numFmtId'), ''), re.I)) for s in every(STYLES, 'cellXfs') for x in s]


def value(c):
    v, k, s = next((x.text or '' for x in every(c, 'v')), ''), c.get('t'), int(c.get('s') or 0)
    if k == 's' and v: return WORDS[int(v)]
    if k == 'inlineStr': return text(c)
    return (datetime(1899, 12, 30) + timedelta(days=float(v))).strftime('%Y-%m-%d %H:%M' if float(v) % 1 else '%Y-%m-%d') if v and not k and s < len(DAY) and DAY[s] else v


WHERE = {r.get('Id'): r.get('Target').lstrip('/') for r in part('xl/_rels/workbook.xml.rels')}
for s in every(part('xl/workbook.xml'), 'sheet'):
    p = WHERE.get(next((v for k, v in s.attrib.items() if k.endswith('}id')), ''), '')
    print('[sheet %s]' % s.get('name'))
    for r in every(part(p if p.startswith('xl/') else 'xl/' + p), 'row'):
        row = {}
        for c in every(r, 'c'):
            k = 0
            for ch in re.match('[A-Z]*', c.get('r') or '')[0]: k = k * 26 + ord(ch) - 64
            row[k or len(row) + 1] = re.sub(r'\s+', ' ', value(c))
        print('\t'.join(row.get(i, '') for i in range(1, max(row, default=0) + 1)))
