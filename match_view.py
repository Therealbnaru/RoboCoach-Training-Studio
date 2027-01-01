"""Read-only local review of cached V3 samples. Does not import evaluation frames."""
import json,csv
from pathlib import Path
import tkinter as tk
from tkinter import ttk
from PIL import Image,ImageTk,ImageDraw


ROOT=Path(__file__).resolve().parent/'private/full-match-v3'
def show(parent):
    win=tk.Toplevel(parent)
    win.title('Training Studio / Full match review / V3')
    top=ttk.Frame(win)
    top.pack(fill='x')
    ttk.Label(top,text='Evaluation only    •    Green = detected    Amber = held    Pink = filtered    Purple = hint').pack(side='left')
    strict=tk.BooleanVar(win,value=True)
    panel=ttk.Label(win)
    status=ttk.Label(win)
    entries=[]
    choices=ttk.Combobox(win,state='readonly',width=68)
    for path in sorted(ROOT.glob('*/queue.csv')):
        folder=path.parent
        if not (folder/'stability.json').exists():continue
        with path.open() as f:lookup={int(r['index']):r for r in csv.DictReader(f)}
        with (folder/'frames.jsonl').open() as f,(folder/'replayed.jsonl').open() as new:
            for i,line in enumerate(f):
                updated=next(new)
                if i in lookup:
                    row=json.loads(line)
                    info=lookup[i]
                    label=f"{folder.name}    {row['time']:.1f}s    {info['reason']} ({info['value']})"
                    entries.append((label,folder/f'review-{i}.jpg',row,json.loads(updated)))
    def draw(event=None):
        if not entries:return
        _,path,row,kept=entries[choices.current()]
        with Image.open(path) as src:im=src.convert('RGB')
        pen=ImageDraw.Draw(im)
        changes=len(row['tracks'])-len(kept['tracks'])
        if strict.get():row=kept
        tracks=row['tracks']
        for group,hidden in [(tracks,False),(row['hidden'],True)]:
            for ident,k,(x,y),age in group:
                color='#ff57c1' if hidden else '#d490ff' if k=='ToggleHint' else '#ffbf56' if age else '#52ff95'
                pen.ellipse((x-5,y-5,x+5,y+5),outline=color,width=2)
                pen.text((x+5,y-9),k[0]+str(ident),fill=color,stroke_width=1,stroke_fill='black')
        panel.photo=ImageTk.PhotoImage(im)
        panel.config(image=panel.photo)
        status.config(text=f"{len(entries)} review samples     {sum(t[3]>0 for t in tracks)} held     {len(row['hidden'])} filtered     {changes} fewer visible with stabilization")
    def move(delta):
        if entries:
            choices.current((choices.current()+delta)%len(entries))
            draw()
    ttk.Checkbutton(top,text='Use improved tracking',variable=strict,command=draw).pack(side='right')
    bar=ttk.Frame(win)
    bar.pack()
    choices.pack()
    choices.bind('<<ComboboxSelected>>',draw)
    for title,delta in [('Previous',-1),('Next',1)]:
        ttk.Button(bar,text=title,command=lambda d=delta:move(d)).pack(side='left')
    panel.pack()
    status.pack()
    choices['values']=[e[0] for e in entries]
    if entries:move(1)
    else:status.config(text='No completed match reports available.')
    return win
