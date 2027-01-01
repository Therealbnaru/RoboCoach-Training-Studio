"""Read-only review of the archived training set, separate from live corrections."""
import json, csv
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageDraw, ImageTk
from dataset_view import ROOT, TRAIN

def v2_rows():
    folder=ROOT/'dataset-v2'
    rows=[]
    with (folder/'changes.csv').open(newline='') as f:
        for change in csv.DictReader(f):
            line=change['original_or_added_box']
            if not line: continue
            filename=change['frame']+'.png'
            with Image.open(folder/'images/train'/filename) as image:
                w,h=image.size
            coords=[float(x) for x in line.split()[1:]]
            pts=[(x*w,y*h) for x,y in zip(coords[::2],coords[1::2])]
            label=change['original_or_added_class']
            action=change['action']
            if action=='reclassify': label='PIN'
            rows.append(dict(kind=action,file=filename,label=label,row=change['original_row'],
                             points=pts,other=[],detail=change['reason']))
    return rows

def show(parent,v2=False):
    path=ROOT/'audit-all70/report.json'
    if not path.is_file():
        from tkinter import messagebox
        messagebox.showinfo('Audit','Run annotation_audit.py to generate the archive report.')
        return
    report=json.loads(path.read_text())
    rows=v2_rows() if v2 else report['issues']
    folder=ROOT/'dataset-v2' if v2 else None
    win=tk.Toplevel(parent)
    win.title('RoboCoach  /  Annotation audit')
    win.geometry('1060x710')
    bg='#101820'
    win.configure(bg=bg)
    def label(text,color='#d4e3ed',size=11):
        w=tk.Label(win,text=text,bg=bg,fg=color,font=('Segoe UI',size),anchor='w')
        w.pack(fill='x',padx=18,pady=4)
        return w
    if v2:
        counts=json.loads((folder/'comparison.json').read_text())['counts']
        label('Dataset v2    /    Reviewed changes','#78ebbd',16)
        label(f"{sum(counts.values()):,} boxes     Row numbers refer to the original export. Removed boxes are shown for comparison.")
    else:
        label('Annotation audit    /    Original 70-frame training export','#78ebbd',16)
        label(f"{report['counts']['rows']:,} saved boxes     {len(rows)} flags     Read-only snapshot. Model disagreements need review.")
    bar=tk.Frame(win,bg=bg)
    bar.pack(fill='x',padx=18,pady=6)
    kinds=sorted(set(r['kind'] for r in rows))
    select=ttk.Combobox(bar,state='readonly',values=['All flags']+kinds)
    select.current(0)
    select.pack(side='left')
    if not v2 and (ROOT/'dataset-v2/changes.csv').exists():
        ttk.Button(bar,text='Dataset v2',command=lambda:show(parent,True)).pack(side='left',padx=10)
    zoom=tk.BooleanVar(value=True)
    draw=tk.BooleanVar(value=True)
    detail=label('','#ffd16b')
    body=tk.Frame(win,bg=bg)
    body.pack(fill='both',expand=True,padx=18,pady=8)
    tree=ttk.Treeview(body,columns=('issue','class','row'),show='headings',selectmode='browse')
    for col,w in zip(tree['columns'],(110,100,50)):
        tree.heading(col,text=col.title())
        tree.column(col,width=w,minwidth=40)
    scroll=ttk.Scrollbar(body,command=tree.yview)
    tree.configure(yscrollcommand=scroll.set)
    tree.pack(side='left',fill='y')
    scroll.pack(side='left',fill='y')
    canvas=tk.Canvas(body,bg='#090f14',highlightthickness=0)
    canvas.pack(fill='both',expand=True,padx=(10,0))
    if v2: label('Orange = region affected by the selected decision. Switch off Zoom to see the field.')
    else: label('Orange = flagged box     Cyan = overlapping label     Switch off Zoom to inspect the full field.')
    def preview(event=None):
        if not tree.selection(): return
        r=rows[int(tree.selection()[0])]
        detail.config(text=r['file']+'    /    '+r['detail'])
        canvas.delete('all')
        w,h=canvas.winfo_width(),canvas.winfo_height()
        if min(w,h)<10: return
        try:
            with Image.open((folder/'images/train' if v2 else TRAIN)/r['file']) as source: im=source.convert('RGB')
        except OSError:
            canvas.create_text(w/2,h/2,text='Image unavailable',fill='white')
            return
        if draw.get():
            pen=ImageDraw.Draw(im)
            for key,color in [('other','#53efff'),('points','#ff982b')]:
                pts=[tuple(a) for a in r[key]]
                if pts: pen.polygon(pts,outline=color,width=2)
        if r['points'] and zoom.get():
            xs,ys=zip(*r['points'])
            im=im.crop((max(0,min(xs)-105),max(0,min(ys)-100),
                        min(im.width,max(xs)+105),min(im.height,max(ys)+100)))
        scale=min(w/im.width,h/im.height)
        canvas.photo=ImageTk.PhotoImage(im.resize((int(im.width*scale),int(im.height*scale))))
        canvas.create_image(w/2,h/2,image=canvas.photo)
    def populate(event=None):
        tree.delete(*tree.get_children())
        for i,r in enumerate(rows):
            if select.current()==0 or r['kind']==select.get():
                tree.insert('','end',iid=str(i),values=(r['kind'],r['label'],r['row']))
        if tree.get_children(): tree.selection_set(tree.get_children()[0])
    for text,flag in [('Zoom',zoom),('Show boxes',draw)]:
        ttk.Checkbutton(bar,text=text,variable=flag,command=preview).pack(side='right',padx=4)
    tree.bind('<<TreeviewSelect>>',preview)
    canvas.bind('<Configure>',preview)
    select.bind('<<ComboboxSelected>>',populate)
    populate()
    return win
