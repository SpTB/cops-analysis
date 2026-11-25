"""Render the human pilot report from verified JSON content and figure PNGs.

Run with the bundled artifact Python (ReportLab); numerical analysis and
plotting run separately so the report renderer needs no scientific packages.
"""
from pathlib import Path
import argparse
import json
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak, KeepTogether

NAVY=colors.HexColor('#17354b'); TEAL=colors.HexColor('#0e7278'); MUTED=colors.HexColor('#526571'); PALE=colors.HexColor('#f0f5f6'); LINE=colors.HexColor('#d6e1e5')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('content');parser.add_argument('--output',required=True);args=parser.parse_args()
    content_path=Path(args.content).resolve();data=json.loads(content_path.read_text(encoding='utf-8'));root=content_path.parent
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name='ReportTitle',fontName='Helvetica-Bold',fontSize=24,leading=28,textColor=NAVY,spaceAfter=10))
    styles.add(ParagraphStyle(name='ReportSubtitle',fontName='Helvetica',fontSize=11,leading=15,textColor=MUTED,spaceAfter=14))
    styles.add(ParagraphStyle(name='ReportHeading',fontName='Helvetica-Bold',fontSize=15,leading=19,textColor=NAVY,spaceAfter=10))
    styles.add(ParagraphStyle(name='ReportBody',fontName='Helvetica',fontSize=9.4,leading=13,textColor=NAVY,spaceAfter=8))
    styles.add(ParagraphStyle(name='ReportCaption',fontName='Helvetica',fontSize=8,leading=10.5,textColor=MUTED,spaceAfter=10))
    styles.add(ParagraphStyle(name='ReportSmall',fontName='Helvetica',fontSize=8.4,leading=11,textColor=NAVY,spaceAfter=5))
    styles.add(ParagraphStyle(name='Metric',fontName='Helvetica-Bold',fontSize=17,leading=21,textColor=TEAL))
    def para(s,style='ReportBody'):
        return Paragraph(s,styles[style])
    def figure(name,max_height=340):
        path=root/name;w,h=ImageReader(str(path)).getSize();scale=min(499/w,max_height/h)
        return Image(str(path),width=w*scale,height=h*scale)
    story=[]
    story.append(para(data['title'],'ReportTitle'));story.append(para(data['subtitle'],'ReportSubtitle'))
    rows=[]
    metrics=data['metrics']
    for i in range(0,len(metrics),3):
        row=[]
        for metric in metrics[i:i+3]:
            row.append([para(escape(str(metric['value'])),'Metric'),para(escape(metric['label']),'ReportCaption')])
        rows.append(row)
    metric_table=Table(rows,colWidths=[166.3]*3)
    metric_table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),PALE),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),10),('RIGHTPADDING',(0,0),(-1,-1),8),('TOPPADDING',(0,0),(-1,-1),9),('BOTTOMPADDING',(0,0),(-1,-1),4),('LINEBELOW',(0,0),(-1,-1),.5,colors.white)]))
    story.extend([metric_table,Spacer(1,12)])
    for item in data['overview']:story.append(para(item))
    story.append(figure('qc_overview.png',270));story.append(para(data['overview_caption'],'ReportCaption'))
    for section in data['pages']:
        story.append(PageBreak());story.append(para(section['title'],'ReportHeading'))
        if section.get('intro'):story.append(para(section['intro']))
        if section.get('figure'):story.append(figure(section['figure'],section.get('figure_height',350)))
        if section.get('caption'):story.append(para(section['caption'],'ReportCaption'))
        for item in section.get('paragraphs',[]):story.append(para(item))
        if section.get('table'):
            table_data=[[para(escape(str(v)),'ReportSmall') for v in row] for row in section['table']]
            widths=section.get('column_widths',[499/len(table_data[0])]*len(table_data[0]))
            table=Table(table_data,colWidths=widths,repeatRows=1)
            table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),PALE),('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),.7,LINE),('LINEBELOW',(0,1),(-1,-1),.25,LINE),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),4)]));story.append(table)
    def page(canvas,doc):
        canvas.saveState();w,h=A4
        canvas.setStrokeColor(LINE);canvas.line(48,40,w-48,40)
        canvas.setFont('Helvetica',7.5);canvas.setFillColor(MUTED)
        canvas.drawString(48,27,data.get('footer','Human pilot quality and vector CCG'))
        canvas.drawRightString(w-48,27,str(doc.page));canvas.restoreState()
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    doc=SimpleDocTemplate(str(output),pagesize=A4,leftMargin=48,rightMargin=48,topMargin=40,bottomMargin=52,title=data['title'],author='CoPs analysis',allowSplitting=True)
    doc.build(story,onFirstPage=page,onLaterPages=page)
    print(output)


if __name__=='__main__':main()
