"""Per-goal stack review for the fixed-camera Starship pilot only."""
import csv, json, math, sqlite3
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageDraw, ImageTk
from dataset_view import ROOT

BATCH=ROOT/'AI-review-v1'
DB=ROOT/'starship-goals.sqlite3'
ANCHORS={'left red':(306,303),'rear red':(415,274),'center black':(516,323),
         'left black':(250,378),'front black':(371,434),'rear black':(598,268),
         'right black':(718,293),'front blue':(695,439),'right blue':(798,377)}
COLORS=('red','blue','yellow')

def drafts():
    with (BATCH/'pins.csv').open() as f: pins=list(csv.DictReader(f))
    rows=[]
    for t in json.loads((BATCH/'tasks.json').read_text()):
        d=t['data']
        centers=[]
        for b in t['predictions'][0]['result']:
            v=b['value']
            if v['rectanglelabels']==['Goals']:
                centers.append(((v['x']+v['width']/2)*9.6,(v['y']+v['height']/2)*5.4))
        for goal,anchor in ANCHORS.items():
            nearby=[c for c in centers if math.dist(c,anchor)<48]
            if len(nearby)>1: raise ValueError('Ambiguous camera alignment')
            if not nearby and (d['frame'],goal)!=(2115,'center black'):
                raise ValueError('Unexpected goal location')
            matches=[p for p in pins if int(p['frame'])==d['frame'] and
                     p['placement']!='off_goal' and
                     ('center black' if p['context']=='robot over center' else p['context'])==goal]
            counts=[sum(p['color']==c and p['placement']=='on_goal' for p in matches) for c in COLORS]
            unsure=sum(p['placement']=='uncertain' for p in matches)
            rows.append(dict(frame=d['frame'],time=d['seconds'],goal=goal,counts=counts,unsure=unsure,
                             missing=not nearby,center=nearby[0] if nearby else (494,294),
                             image=BATCH/Path(d['image']).name))
    return sorted(rows,key=lambda r:(not r['unsure'],r['time']))

def connect(path):
    db=sqlite3.connect(path)
    db.execute('CREATE TABLE IF NOT EXISTS reviews(frame INTEGER,goal TEXT,red INTEGER,blue INTEGER,yellow INTEGER,status TEXT,PRIMARY KEY(frame,goal))')
    return db

def save(db,row,values,status):
    nums=[int(v) for v in values]
    if len(nums)!=3 or min(nums)<0 or status not in ('Verified','Unclear'): raise ValueError()
    with db:
        db.execute('INSERT OR REPLACE INTO reviews VALUES(?,?,?,?,?,?)',(row['frame'],row['goal'],*nums,status))

def export(db,path):
    with path.open('x',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['frame','goal',*COLORS,'status'])
        writer.writerows(db.execute("SELECT * FROM reviews WHERE status='Verified' ORDER BY frame,goal"))

def show(parent,path=DB):
    rows=drafts()
    notes={}
    temporal=ROOT/'field-temporal-v1.csv'
    if temporal.exists():
        with temporal.open() as f:
            notes={(int(r['frame']),r['target']):r['evidence'] for r in csv.DictReader(f)
                   if r['event']=='Starship' and r['evidence']}
    db=connect(path)
    win=tk.Toplevel(parent)
    win.title('RoboCoach  /  Goal review')
    win.geometry('1020x710')
    win.configure(bg='#101820')
    win.bind('<Destroy>',lambda e:db.close() if e.widget==win else None)
    def label(text):
        widget=tk.Label(win,text=text,bg='#101820',fg='#78ebbd',font=('Segoe UI',12))
        widget.pack(pady=7)
        return widget
    heading=label('Starship skills   /   Visible pin halves by goal')
    bar=ttk.Frame(win)
    bar.pack(side='bottom',pady=14)
    if (ROOT/'field-drafts-v1.csv').exists():
        import field_review
        ttk.Button(bar,text='WAVE + toggles',command=lambda:field_review.show(win)).pack(side='left',padx=4)
    status=label('Select a goal. Drafts are excluded from verified exports.')
    body=ttk.Frame(win)
    body.pack(fill='both',expand=True,padx=15)
    table=ttk.Treeview(body,columns=('Time','Goal','Status'),show='headings',selectmode='browse')
    for key,width in zip(table['columns'],(72,120,104)):
        table.heading(key,text=key)
        table.column(key,width=width)
    table.pack(side='left',fill='y')
    scroll=ttk.Scrollbar(body,command=table.yview)
    scroll.pack(side='left',fill='y')
    table.configure(yscrollcommand=scroll.set)
    canvas=tk.Canvas(body,bg='#091016',highlightthickness=0)
    canvas.pack(fill='both',expand=True)
    fields=[]
    for color in COLORS:
        ttk.Label(bar,text=color.title()).pack(side='left',padx=6)
        entry=ttk.Entry(bar,width=4)
        entry.pack(side='left')
        fields.append(entry)
    def refresh():
        saved={(r[0],r[1]):r[2:] for r in db.execute('SELECT * FROM reviews')}
        for i,r in enumerate(rows):
            record=saved.get((r['frame'],r['goal']))
            state=record[-1] if record else ('Check' if r['unsure'] else 'Draft')
            values=(f"{r['time']:.2f}s",r['goal'],state)
            if table.exists(str(i)): table.item(str(i),values=values)
            else: table.insert('','end',iid=str(i),values=values)
        heading.config(text=f"Starship skills    /    {sum(v[-1]=='Verified' for v in saved.values())} of {len(rows)} goals verified    /    Visible halves only")
    def preview(event=None):
        if not table.selection():return
        r=rows[int(table.selection()[0])]
        saved=db.execute('SELECT red,blue,yellow FROM reviews WHERE frame=? AND goal=?',(r['frame'],r['goal'])).fetchone()
        for e,n in zip(fields,saved or r['counts']):
            e.delete(0,'end')
            e.insert(0,n)
        status.config(text=f"{r['goal']}   /   {r['unsure']} uncertain halves excluded from draft. "+('Base hidden. Location estimated.' if r['missing'] else 'Orange marks the goal base.'))
        if (r['frame'],r['goal']) in notes:
            status.config(text=notes[r['frame'],r['goal']]+' Skills preview only.')
        paint()
    def paint(event=None):
        if not table.selection():return
        r=rows[int(table.selection()[0])]
        x,y=[round(z*2) for z in r['center']]
        with Image.open(r['image']) as img:
            tile=img.crop((x-224,max(0,y-427),x+224,y+105))
        draw=ImageDraw.Draw(tile)
        draw.rectangle((175,tile.height-150,273,tile.height-60),outline='#ffb445',width=2)
        w,h=canvas.winfo_width(),canvas.winfo_height()
        if min(w,h)<10:return
        scale=min(w/tile.width,h/tile.height)
        canvas.photo=ImageTk.PhotoImage(tile.resize((round(tile.width*scale),round(tile.height*scale))))
        canvas.delete('all')
        canvas.create_image(w/2,h/2,image=canvas.photo)
    def commit(state):
        i=int(table.selection()[0])
        try:save(db,rows[i],[e.get() for e in fields],state)
        except (ValueError,OverflowError):
            messagebox.showerror('Counts','Use nonnegative whole numbers.',parent=win)
            return
        refresh()
        j=str(min(i+1,len(rows)-1))
        table.selection_set(j)
        table.see(j)
    def download():
        import time
        if not db.execute("SELECT 1 FROM reviews WHERE status='Verified'").fetchone():
            messagebox.showinfo('Export','No verified counts yet.',parent=win)
            return
        target=ROOT/f'verified-goals-{time.time_ns()}.csv'
        export(db,target)
        messagebox.showinfo('Verified counts',str(target),parent=win)
    for name,fn in [('Verify counts',lambda:commit('Verified')),('Mark unclear',lambda:commit('Unclear')),('Export verified',download)]:
        ttk.Button(bar,text=name,command=fn).pack(side='left',padx=6)
    table.bind('<<TreeviewSelect>>',preview)
    canvas.bind('<Configure>',paint)
    refresh()
    table.selection_set('0')
    return win
