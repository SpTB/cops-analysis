"""Render the checked-in human report setup guides with ReportLab."""
from pathlib import Path
from xml.sax.saxutils import escape
import argparse

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Preformatted, PageBreak


GUIDES = {
    'windows': dict(source='SETUP_NEW_PC.txt', output='setup_new_pc.pdf',
                    heading='Human reports on a new PC',
                    title='CoPs human report setup on a new Windows PC',
                    footer='CoPs human reports | Windows setup | 2026-12-01'),
    'mac-linux': dict(source='SETUP_MAC_LINUX.txt', output='setup_mac_linux.pdf',
                      heading='Human reports on macOS and Linux',
                      title='CoPs human report setup on macOS and Linux',
                      footer='CoPs human reports | macOS and Linux setup | 2026-12-02'),
}


def build(source, output, *, platform='windows'):
    source,output=Path(source),Path(output)
    guide=GUIDES[platform]
    navy=colors.HexColor('#17354b');teal=colors.HexColor('#0e7278')
    muted=colors.HexColor('#526571');line=colors.HexColor('#d6e1e5')
    styles={
        'title':ParagraphStyle('Title',fontName='Helvetica-Bold',fontSize=22,leading=27,textColor=navy,spaceAfter=9),
        'subtitle':ParagraphStyle('Subtitle',fontName='Helvetica',fontSize=10,leading=14,textColor=muted,spaceAfter=13),
        'heading':ParagraphStyle('Heading',fontName='Helvetica-Bold',fontSize=12.5,leading=16,textColor=teal,spaceBefore=11,spaceAfter=7,keepWithNext=True),
        'body':ParagraphStyle('Body',fontName='Helvetica',fontSize=9.4,leading=13,textColor=navy,spaceAfter=7),
        'code':ParagraphStyle('Code',fontName='Courier',fontSize=8.2,leading=11,backColor=colors.HexColor('#f0f5f6'),borderPadding=7,spaceBefore=3,spaceAfter=10),
    }
    pages=source.read_text(encoding='utf-8').split('===PAGE===')
    story=[]
    for number,page in enumerate(pages):
        if number:story.append(PageBreak())
        lines=page.strip().splitlines()
        if number==0:
            story.extend([Paragraph(guide['heading'],styles['title']),Paragraph(escape(lines[1]),styles['subtitle'])])
            lines=lines[2:]
        paragraph=[];code=[]
        def flush():
            if paragraph:
                text=' '.join(paragraph)
                if text.startswith('https://'):
                    text=f'<link href="{escape(text)}" color="#0e7278">{escape(text)}</link>'
                else:text=escape(text)
                story.append(Paragraph(text,styles['body']));paragraph.clear()
            if code:
                story.append(Preformatted('\n'.join(code),styles['code']));code.clear()
        for text in lines:
            if not text.strip():flush();continue
            if len(text)>2 and text[0].isdigit() and text[1:3]=='. ':
                flush();story.append(Paragraph(escape(text),styles['heading']))
            elif text.strip().startswith('https://'):
                flush();url=text.strip()
                story.append(Paragraph(f'<link href="{escape(url)}" color="#0e7278">{escape(url)}</link>',styles['body']))
            elif text.startswith('  ') and paragraph and paragraph[0].startswith('- '):
                paragraph.append(text.strip())
            elif text.startswith('  '):
                if paragraph:flush()
                code.append(text[2:])
            elif text.startswith('- '):
                flush();paragraph.append(text)
            else:
                if code:flush()
                paragraph.append(text)
        flush()
    def footer(canvas,doc):
        canvas.saveState();w,_=A4
        canvas.setStrokeColor(line);canvas.line(44,39,w-44,39)
        canvas.setFont('Helvetica',8);canvas.setFillColor(muted)
        canvas.drawString(44,26,guide['footer'])
        canvas.drawRightString(w-44,26,str(doc.page));canvas.restoreState()
    output.parent.mkdir(parents=True,exist_ok=True)
    doc=SimpleDocTemplate(str(output),pagesize=A4,leftMargin=44,rightMargin=44,topMargin=35,bottomMargin=52,
        title=guide['title'],author='CoPs analysis')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    return output


if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--platform', choices=tuple(GUIDES), default='windows')
    parser.add_argument('--source', type=Path)
    parser.add_argument('--output', type=Path)
    args=parser.parse_args()
    guide=GUIDES[args.platform]
    source=args.source or root/'human'/guide['source']
    output=args.output or root/'human'/guide['output']
    print(build(source, output, platform=args.platform))
