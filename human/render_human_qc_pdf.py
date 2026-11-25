"""Render a session-specific QC content JSON with bundled ReportLab.

Numerical analysis runs separately. This renderer reads only the report JSON
and local figure PNGs; it has no access to raw recordings or model fitting.
"""
from pathlib import Path
import argparse
import json
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak

NAVY=colors.HexColor('#17354b');TEAL=colors.HexColor('#0e7278');MUTED=colors.HexColor('#526571')
PALE=colors.HexColor('#f0f5f6');LINE=colors.HexColor('#d6e1e5')
# SimpleDocTemplate's frame includes 6-point left/right padding.
CONTENT_WIDTH=A4[0]-2*48-12


def footer_text(text,max_width,font='Helvetica',size=7.5):
    text=str(text)
    if stringWidth(text,font,size)<=max_width:return text
    while text and stringWidth(text+'...',font,size)>max_width:text=text[:-1]
    return text.rstrip()+'...'


def render(content_path,output):
    content_path=Path(content_path).resolve();root=content_path.parent
    data=json.loads(content_path.read_text(encoding='utf-8-sig'))
    styles=getSampleStyleSheet()
    for name,font,size,leading,color,after in [
        ('ReportTitle','Helvetica-Bold',24,28,NAVY,10),('ReportSubtitle','Helvetica',11,15,MUTED,14),
        ('ReportHeading','Helvetica-Bold',15,19,NAVY,10),('ReportBody','Helvetica',9.4,13,NAVY,8),
        ('ReportCaption','Helvetica',8,10.5,MUTED,10),('ReportSmall','Helvetica',8.4,11,NAVY,5),
        ('Metric','Helvetica-Bold',17,21,TEAL,0)]:
        styles.add(ParagraphStyle(name=name,fontName=font,fontSize=size,leading=leading,textColor=color,spaceAfter=after))
    def para(text,style='ReportBody',markup=True):
        text=str(text)
        return Paragraph(text if markup else escape(text),styles[style])
    def figure(name,max_height=340):
        file=root/name;width,height=ImageReader(str(file)).getSize()
        scale=min(CONTENT_WIDTH/width,max_height/height)
        return Image(str(file),width=width*scale,height=height*scale)
    story=[para(data['title'],'ReportTitle',False),para(data.get('subtitle',''),'ReportSubtitle',False)]
    metrics=data.get('metrics',[]);rows=[]
    for i in range(0,len(metrics),3):
        row=[]
        for item in metrics[i:i+3]:row.append([para(item['value'],'Metric',False),para(item['label'],'ReportCaption',False)])
        row.extend(['']*(3-len(row)));rows.append(row)
    if rows:
        table=Table(rows,colWidths=[CONTENT_WIDTH/3]*3)
        table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),PALE),('VALIGN',(0,0),(-1,-1),'TOP'),
            ('LEFTPADDING',(0,0),(-1,-1),10),('RIGHTPADDING',(0,0),(-1,-1),8),('TOPPADDING',(0,0),(-1,-1),9),
            ('BOTTOMPADDING',(0,0),(-1,-1),4),('LINEBELOW',(0,0),(-1,-1),.5,colors.white)]))
        story.extend([table,Spacer(1,12)])
    for text in data.get('overview',[]):story.append(para(text))
    overview_figure=data.get('overview_figure','qc_overview.png')
    if overview_figure:story.append(figure(overview_figure,data.get('overview_figure_height',255)))
    if data.get('overview_caption'):story.append(para(data['overview_caption'],'ReportCaption'))
    for section in data.get('pages',[]):
        story.extend([PageBreak(),para(section['title'],'ReportHeading',False)])
        if section.get('intro'):story.append(para(section['intro']))
        if section.get('figure'):story.append(figure(section['figure'],section.get('figure_height',340)))
        if section.get('caption'):story.append(para(section['caption'],'ReportCaption'))
        for text in section.get('paragraphs',[]):story.append(para(text))
        if section.get('table'):
            cells=[[para(value,'ReportSmall',False) for value in row] for row in section['table']]
            count=len(cells[0]);widths=section.get('column_widths',[CONTENT_WIDTH/count]*count)
            if len(widths)!=count:raise ValueError('Table column widths do not match its data')
            if sum(widths)>CONTENT_WIDTH:widths=[width*CONTENT_WIDTH/sum(widths) for width in widths]
            table=Table(cells,colWidths=widths,repeatRows=1,hAlign='LEFT')
            table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),PALE),('VALIGN',(0,0),(-1,-1),'TOP'),
                ('LINEBELOW',(0,0),(-1,0),.7,LINE),('LINEBELOW',(0,1),(-1,-1),.25,LINE),
                ('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),
                ('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),4)]))
            story.append(table)
    def page(canvas,doc):
        canvas.saveState();width,_=A4;canvas.setStrokeColor(LINE);canvas.line(48,40,width-48,40)
        canvas.setFont('Helvetica',7.5);canvas.setFillColor(MUTED)
        label=footer_text(data.get('footer','Human session quality and vector CCG'),width-2*48-30)
        canvas.drawString(48,27,label);canvas.drawRightString(width-48,27,str(doc.page));canvas.restoreState()
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    document=SimpleDocTemplate(str(output),pagesize=A4,leftMargin=48,rightMargin=48,topMargin=40,bottomMargin=52,
        title=data['title'],author='CoPs analysis',allowSplitting=True)
    document.build(story,onFirstPage=page,onLaterPages=page)
    return output


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('content',type=Path)
    parser.add_argument('--output',required=True,type=Path);args=parser.parse_args(argv)
    print(render(args.content,args.output))


if __name__=='__main__':main()
