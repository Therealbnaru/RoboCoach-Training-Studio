"""Read-only training inventory and event-level evaluation reservations."""
from pathlib import Path
import hashlib, json, csv
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parent/'private'
TRAIN = Path.home()/'Documents/Codex/2026-11-15/alr/work/labeling-pilot/training-review/label-studio-reviewed-ukf39vew/images/train'
RESERVED = ROOT/'five-events/reserved.json'
SOURCES = {
    'Speedway':(('speedway','finals'),'Angled broadcast','Purple lighting'),
    'Highlander':(('highlander',),'High end view','Wide field'),
    'Starship skills':(('starship','skills'),'Low end view','Single robot'),
    'Silk Road':(('silk',),'Low diagonal','Close sidelines')}
EVENTS = {
    'Mall_of_America':('Mall of America','Low diagonal','Foreground people'),
    'One_World_HS':('One World HS','High end view','Inset broadcast'),
    'Rumble_in_the_Desert':('Rumble in the Desert','Distant side','Obstruction / inset'),
    'Smoky_Mountain_Forge_2026_Final':('Smoky Mountain Forge','Low diagonal','Spectators'),
    'WAVE_at_WPI':('WAVE at WPI','Overhead','Glare / small pins')}

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def normalized(s):
    return ''.join(c for c in s.lower() if c.isalnum())

def freeze():
    raw=json.loads((RESERVED.parent/'raw.json').read_text())
    files={r['event']:r['file'] for r in raw}
    if set(files)!=set(EVENTS): raise ValueError('Incomplete event list')
    records=[]
    for k,filename in files.items():
        path=Path.home()/'Downloads'/filename
        records.append(dict(event=EVENTS[k][0],filename=filename,sha256=digest(path)))
    with RESERVED.open('x') as f: json.dump(records,f,indent=2)

def reservation(path,sha):
    for manifest in (ROOT/'full-match-v3').glob('*/complete.json'):
        recording=json.loads(manifest.read_text())
        if recording['sha256']==sha or recording['file']==path.name:
            return manifest.parent.name
    if RESERVED.exists():
        for row in json.loads(RESERVED.read_text()):
            if row['sha256']==sha or normalized(row['event']) in normalized(path.stem):
                return row['event']
    return None

def inventory():
    groups=[]
    images=sorted(TRAIN.glob('*.png'))
    for name,(prefixes,view,condition) in SOURCES.items():
        files=[p for p in images if p.stem.split('_')[0] in prefixes]
        if files: groups.append((name,'Trained',view,condition,'Scored only',files))
    summary=ROOT/'five-events/summary.csv'
    if summary.exists():
        with summary.open() as f: rows=list(csv.DictReader(f))
        for key,(name,view,condition) in EVENTS.items():
            samples=[r for r in rows if r['event']==key and r['clear_broadcast']=='True']
            files=[summary.parent/(r['id']+'.jpg') for r in samples]
            hits=sum(int(r['hits']) for r in samples)
            tested=sum(int(r['checked']) for r in samples)
            groups.append((name,'Evaluation',view,condition,f'{hits}/{tested} spot checks',files))
    for manifest in sorted(ROOT.glob('*/tasks.json')):
        name=manifest.parent.name
        if name=='AllPins-Legacy70-v1' and (ROOT/'AllPins-Legacy70-v2/tasks.json').exists():
            continue
        if name.startswith('Occlusion-') and (ROOT/('AllPins-'+name[10:].rsplit('-',1)[0]+'-v1')/'tasks.json').exists():
            continue
        if name.startswith('Occlusion-') and name.endswith('-v1') and (ROOT/(name[:-1]+'2')/'tasks.json').exists():
            continue  # Keep earlier drafts in Saved batches only.
        if manifest.parent.name=='2bfd3bff6ae273a6' and (ROOT/'AI-review-v1/tasks.json').exists():
            continue  # same 12 images before review
        tasks=json.loads(manifest.read_text())
        files=[manifest.parent/Path(t['data']['image']).name for t in tasks]
        meta=manifest.parent/'source.json'
        source=json.loads(meta.read_text()) if meta.exists() else {}
        if name.startswith('AllPins-'):
            groups.append((name,'Draft','Mixed','Needs review','All visible',files))
        elif manifest.parent.name.startswith('Occlusion-'):
            groups.append((manifest.parent.name,'Draft','Mixed','Occlusion review','Scored only',files))
        elif manifest.parent.name=='AI-review-v1':
            groups.append(('Starship AI draft','Draft','Low end view','Training source','All visible',files))
        else:
            event=source.get('reserved_event')
            groups.append((event or manifest.parent.name,'Evaluation' if event else 'Unassigned',
                           'Unclassified','Imported batch','Proposals',files))
    return groups

def show(parent):
    groups=inventory()
    win=tk.Toplevel(parent)
    win.title('RoboCoach  /  Dataset coverage')
    win.geometry('995x760')
    win.minsize(830,600)
    bg='#101820'
    win.configure(bg=bg)
    def label(text,size=10,color='#c1d3df'):
        w=tk.Label(win,text=text,fg=color,bg=bg,font=('Segoe UI',size),anchor='w')
        w.pack(fill='x',padx=18,pady=3)
        return w
    label('Dataset coverage',17,'#78ebbd')
    label('     |     '.join(f'{state}   {sum(len(g[-1]) for g in groups if g[1]==state)}' for state in ('Trained','Evaluation','Draft','Unassigned')),12)
    label('Evaluation counts exclude transition screens. Spot checks cover selected pin centers in one frame per event.')
    cols=['Source','Use','Camera','Conditions','Labels / checks','Frames']
    table=ttk.Treeview(win,columns=cols,show='headings',height=10,selectmode='browse')
    for col,width in zip(cols,[190,110,135,175,135,65]):
        table.heading(col,text=col,anchor='w')
        table.column(col,width=width,minwidth=55)
    table.pack(fill='x',padx=18,pady=7)
    for n,row in enumerate(groups):
        table.insert('','end',iid=str(n),values=(*row[:-1],len(row[-1])))
    label('Collection priority: overhead glare and obstructed views from other events. Keep evaluation events out of training.',10,'#78ebbd')
    bar=tk.Frame(win,bg=bg)
    bar.pack(fill='x',padx=18)
    caption=tk.Label(bar,bg=bg,fg='white')
    caption.pack(side='left')
    canvas=tk.Canvas(win,bg='#080e14',highlightthickness=0)
    canvas.pack(fill='both',expand=True,padx=18,pady=10)
    index=0
    def preview(step=0,reset=False):
        nonlocal index
        if not table.selection(): return
        files=groups[int(table.selection()[0])][-1]
        if not files: return
        index=0 if reset else (index+step)%len(files)
        path=files[index]
        caption.config(text=f'{index+1} / {len(files)}     {path.name}')
        canvas.delete('all')
        w,h=canvas.winfo_width(),canvas.winfo_height()
        if min(w,h)<10: return
        try:
            with Image.open(path) as im:
                im.thumbnail((w,h))
                canvas.photo=ImageTk.PhotoImage(im)
        except OSError:
            canvas.create_text(w/2,h/2,text='Image unavailable',fill='white')
            return
        canvas.create_image(w/2,h/2,image=canvas.photo)
    for title,step in [('Next',1),('Previous',-1)]:
        ttk.Button(bar,text=title,command=lambda n=step:preview(n)).pack(side='right')
    table.bind('<<TreeviewSelect>>',lambda e:preview(reset=True))
    canvas.bind('<Configure>',lambda e:preview())
    if groups: table.selection_set('0')
    return win

if __name__=='__main__': freeze()
