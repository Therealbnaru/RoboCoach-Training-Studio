"""Local field review. WAVE IDs are sample IDs, not video frame numbers."""
import csv
import sqlite3
import time
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
from dataset_view import ROOT

from eligibility import screen

SOURCE = ROOT / 'field-temporal-v1.csv'
if not SOURCE.exists():
    SOURCE = ROOT / 'field-drafts-v1.csv'
DB = ROOT / 'field-review.sqlite3'
OPTIONS = ('unknown', 'red', 'blue', 'yellow')


def load():
    import goal_review
    images = {r['frame']:r['image'] for r in goal_review.drafts()}
    with SOURCE.open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        star = r['event'] == 'Starship'
        r['image'] = images[int(r['frame'])] if star else ROOT/'five-events'/(r['frame']+'.jpg')
    # Starship counts keep their original editor and review history.
    return [r for r in rows if r['event'] != 'Starship' or r['top']]


def connect(path):
    db = sqlite3.connect(path)
    db.execute("""CREATE TABLE IF NOT EXISTS decisions(
        event TEXT, sample TEXT, target TEXT, red INTEGER, blue INTEGER, yellow INTEGER,
        top TEXT, field_face TEXT, status TEXT, PRIMARY KEY(event,sample,target))""")
    return db


def key(r):
    return r['event'], r['frame'], r['target']


def save(db, r, values, state):
    if state not in ('Verified', 'Unclear'):
        raise ValueError
    if r['top']:
        if len(values)!=2 or any(v not in OPTIONS for v in values):
            raise ValueError
        if state=='Verified' and 'unknown' in values:
            raise ValueError
        data = [None]*3 + values
    else:
        data = [int(v) for v in values]
        if len(data)!=3 or min(data)<0:
            raise ValueError
        data += [None,None]
    with db:
        db.execute('INSERT OR REPLACE INTO decisions VALUES(?,?,?,?,?,?,?,?,?)', (*key(r), *data, state))


def export(db, path):
    cursor = db.execute("SELECT * FROM decisions WHERE status='Verified' ORDER BY event, sample, target")
    with path.open('x', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([c[0] for c in cursor.description])
        writer.writerows(cursor)


def show(parent, path=DB):
    rows = load()
    db = connect(path)
    win = tk.Toplevel(parent)
    win.title('Field review   /   WAVE goals and both recordings’ toggles')
    win.geometry('990x620')
    win.bind('<Destroy>', lambda e: db.close() if e.widget==win else None)
    group = ttk.Combobox(win, state='readonly', values=['WAVE goals','WAVE toggles','Starship toggles'])
    group.current(0)
    group.pack(pady=6)
    bar = ttk.Frame(win)
    bar.pack(side='bottom', pady=10)
    note = ttk.Label(win)
    evidence = ttk.Label(win,wraplength=920)
    evidence.pack(side='bottom')
    note.pack(side='bottom')
    table = ttk.Treeview(win,columns=('Seconds','Target','Status'), show='headings',selectmode='browse')
    for col, width in zip(table['columns'], (75,120,80)):
        table.heading(col,text=col)
        table.column(col,width=width)
    table.pack(side='left',fill='y')
    scroll = ttk.Scrollbar(win,command=table.yview)
    scroll.pack(side='left',fill='y')
    table.configure(yscrollcommand=scroll.set)
    canvas = tk.Canvas(win,bg='#101820',highlightthickness=0)
    canvas.pack(fill='both',expand=True)
    fields = ttk.Frame(bar)
    fields.pack(side='left')
    inputs = []

    def refresh(event=None, index=0):
        saved = {a[:3]:a[3:] for a in db.execute('SELECT * FROM decisions')}
        table.delete(*table.get_children())
        for i,r in enumerate(rows):
            if group.get()!=r['event']+(' toggles' if r['top'] else ' goals'):
                continue
            state = saved[key(r)][-1] if key(r) in saved else ('Check' if r['check']=='1' else 'Draft')
            table.insert('', 'end', iid=str(i), values=(r['seconds'],r['target'],state))
        ids = table.get_children()
        item = ids[min(index,len(ids)-1)]
        table.selection_set(item)
        table.see(item)

    def paint(event=None):
        if not table.selection(): return
        r = rows[int(table.selection()[0])]
        w,h = canvas.winfo_width(),canvas.winfo_height()
        if min(w,h)<10: return
        with Image.open(r['image']) as img:
            img.thumbnail((w,h))
            canvas.photo = ImageTk.PhotoImage(img)
            x,y = int(r['x'])*img.width/960,int(r['y'])*img.height/540
        canvas.delete('all')
        canvas.create_image(0,0,image=canvas.photo,anchor='nw')
        canvas.create_oval(x-19,y-19,x+19,y+19,outline='#ffab38',width=2)

    def select(event):
        if not table.selection(): return
        r = rows[int(table.selection()[0])]
        saved = db.execute('SELECT red,blue,yellow,top,field_face FROM decisions WHERE event=? AND sample=? AND target=?',key(r)).fetchone()
        for child in fields.winfo_children(): child.destroy()
        inputs.clear()
        names = ('top','field_face') if r['top'] else ('red','blue','yellow')
        values = (saved[3:] if r['top'] else saved[:3]) if saved else [r[n] for n in names]
        for name,value in zip(names,values):
            ttk.Label(fields,text=name.replace('_',' ').title()).pack(side='left',padx=4)
            var = tk.StringVar(value=value)
            inputs.append(var)
            widget = ttk.Combobox(fields,textvariable=var,values=OPTIONS,state='readonly',width=10) if r['top'] else ttk.Entry(fields,textvariable=var,width=4)
            widget.pack(side='left')
        evidence.config(text=screen(r)+'   /   '+r.get('evidence',''))
        note.config(text='Use unknown if the inward strip is hidden. Top color alone cannot establish scoring.' if r['top'] else
                    'Visible halves only. Check rows may have incomplete counts, including zero when hidden.')
        paint()

    def commit(state):
        item = table.selection()[0]
        try:
            save(db,rows[int(item)],[v.get() for v in inputs],state)
        except (ValueError,OverflowError):
            messagebox.showerror('Review','Enter whole nonnegative counts or mark unknown colors unclear.',parent=win)
            return
        refresh(index=table.index(item)+1)

    def download():
        target = ROOT/f'verified-field-{time.time_ns()}.csv'
        export(db,target)
        messagebox.showinfo('Verified field rows',str(target),parent=win)

    for title,fn in [('Verify',lambda:commit('Verified')),('Mark unclear',lambda:commit('Unclear')),('Export verified',download)]:
        ttk.Button(bar,text=title,command=fn).pack(side='left',padx=5)
    group.bind('<<ComboboxSelected>>',refresh)
    table.bind('<<TreeviewSelect>>',select)
    canvas.bind('<Configure>',paint)
    refresh()
    return win
