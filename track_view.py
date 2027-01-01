"""Interactive preview of short tracks. No output enters a dataset."""
import threading
import queue
import tkinter as tk
from tkinter import ttk, filedialog
from pathlib import Path
from PIL import Image, ImageTk, ImageDraw

def show(parent):
    win=tk.Toplevel(parent)
    win.title('RoboCoach  /  Tracks')
    bar=ttk.Frame(win)
    bar.pack(fill='x',pady=6)
    start=tk.StringVar(value='65')
    ttk.Label(bar,text='Start (seconds)').pack(side='left')
    ttk.Entry(bar,textvariable=start,width=8).pack(side='left')
    status=ttk.Label(win,text='Choose an 8-second preview. Green = detected. Amber = last seen, with age in seconds.')
    status.pack()
    portrait=tk.BooleanVar(win,value=True)
    framing=ttk.Checkbutton(win,text='Center crop and stabilize portrait videos on next scan',variable=portrait)
    framing.pack()
    import match_view
    ttk.Button(win,text='V3 full match review',command=lambda:match_view.show(win)).pack()
    panel=ttk.Label(win)
    rows=[]
    use_mask=tk.BooleanVar(win,value=True)
    ttk.Checkbutton(bar,text='Field filter',variable=use_mask,
                    command=lambda:draw(slider.get())).pack(side='right')
    playing=False
    timer=None
    stop=threading.Event()
    events=queue.Queue()

    def draw(value):
        if not rows:return
        seconds,frame,reset,tracks=rows[min(int(float(value)),len(rows)-1)]
        image=Image.fromarray(frame[:,:,::-1])
        pen=ImageDraw.Draw(image)
        info='Filter off'
        if use_mask.get():
            from field_mask import filter_tracks,needs_fallback
            tracks,hidden,contours=filter_tracks(tracks)
            info=f'{len(hidden)} pins hidden' if contours else 'Insufficient landmarks'
            if contours and needs_fallback(tracks):
                info='Broad estimate / '+info
            for contour in contours:
                pen.polygon([tuple(point) for point in contour],outline='#52dcff',width=2)
        held=0
        hints=0
        for ident,label,(x,y),age in tracks:
            color='#ffb13b' if age else '#64ffbb'
            held+=bool(age)
            text=label[0]+str(ident)+(f' {age:.1f}s' if age else '')
            if label=='ToggleHint':
                hints+=1
                color='#ed9fff'
                text=f'T?{ident}'
            pen.ellipse((x-7,y-7,x+7,y+7),outline=color,width=2)
            pen.text((x+7,y-14),text,fill=color,stroke_width=2,stroke_fill='#101820')
        panel.photo=ImageTk.PhotoImage(image)
        panel.config(image=panel.photo)
        status.config(text=f'{seconds:.2f}s    Green: {len(tracks)-held-hints} detected    Amber: {held} last seen (s)    Purple: {hints} toggle hints    {info}    Review only'+('    Tracking reset' if reset else ''))

    slider=tk.Scale(win,from_=0,to=1,orient='horizontal',showvalue=False,command=draw)
    slider.pack(fill='x')
    panel.pack()
    def tick():
        nonlocal timer
        if not playing:return
        slider.set((slider.get()+1)%len(rows))
        timer=win.after(200,tick)
    def toggle():
        nonlocal playing
        if not rows:return
        playing=not playing
        play.config(text='Pause' if playing else 'Play')
        if playing:tick()
        elif timer:win.after_cancel(timer)

    def poll():
        while not events.empty():
            item=events.get_nowait()
            if isinstance(item,str):
                for b in buttons:b.config(state='normal')
                cancel.config(state='disabled')
                if item or not rows:status.config(text=item or 'No frames available.')
                return
            rows.append(item)
            slider.config(to=max(1,len(rows)-1))
            slider.set(len(rows)-1)
            draw(len(rows)-1)
        win.after(100,poll)

    def run(pattern=None,seconds=None):
        nonlocal playing
        if pattern:
            path=next((Path.home()/'Downloads').glob(pattern),None)
            if not path:
                status.config(text='Recording missing. Use Open video.')
                return
            start.set(str(seconds))
        else:
            path=filedialog.askopenfilename(parent=win,filetypes=[('Video','*.mp4 *.webm *.avi *.mov *.mkv')])
            if not path:return
        try:offset=float(start.get())
        except ValueError:
            status.config(text='Enter seconds as a number.')
            return
        if playing:toggle()
        stop.clear()
        rows.clear()
        panel.config(image='')
        slider.set(0)
        for b in buttons:b.config(state='disabled')
        cancel.config(state='normal')
        status.config(text='Running local detection…')
        use_portrait=portrait.get()
        def worker():
            try:
                from tracking import scan
                from pipeline import ROOT,ort
                weights=ROOT/'runs/allpins-v3/weights/last.onnx'
                if not weights.is_file():
                    weights = Path(__file__).resolve().parent / "models/v3/last.onnx"
                model=ort.InferenceSession(str(weights),providers=['CPUExecutionProvider'])
                for row in scan(path,offset,stop,model=model,portrait=use_portrait,stable=True):events.put(row)
                events.put('Cancelled' if stop.is_set() else '')
            except Exception as exc:events.put(str(exc))
        threading.Thread(target=worker,daemon=True).start()
        poll()

    buttons=[]
    for name,fn in [('Open video',run),('Starship 65s',lambda:run('*Starship*.webm',65)),('WAVE 94s',lambda:run('WAVE_at*.mp4',94))]:
        b=ttk.Button(bar,text=name,command=fn)
        b.pack(side='left',padx=3)
        buttons.append(b)
    cancel=ttk.Button(bar,text='Cancel',command=stop.set,state='disabled')
    cancel.pack(side='left')
    play=ttk.Button(bar,text='Play',command=toggle)
    play.pack(side='left')
    win.bind('<Destroy>',lambda e:stop.set() if e.widget==win else None)
    return win
