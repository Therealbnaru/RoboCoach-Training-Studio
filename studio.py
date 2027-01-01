from pathlib import Path
import csv
import json, sqlite3, math, subprocess, webbrowser, sys, time
from urllib.parse import unquote
import urllib.request
import tkinter as tk
from tkinter import messagebox, filedialog, simpledialog, ttk
import threading, queue
import dataset_view
import audit_view
import goal_review
import track_view
import catalog_view
from PIL import Image, ImageTk, ImageDraw

work = Path.home() / "Documents/Codex/2026-11-15/alr/work"
db = work / "labeling-studio-data/label_studio.sqlite3"
media = (work / "labeling-pilot/media/images").resolve()
url = "http://127.0.0.1:8080"
palette = {"Toggle":"#affc75","PIN":"#5ce1ff","Goals":"#ffcc64","Matchloader":"#d9aaff"}

def read_project():
    if not db.is_file(): return []
    con = sqlite3.connect(db.as_uri()+"?mode=ro", uri=True)
    try:
        rows = con.execute("""SELECT t.id,t.data,
            (SELECT result FROM task_completion WHERE task_id=t.id AND was_cancelled=0
             ORDER BY updated_at DESC,id DESC LIMIT 1),
            EXISTS(SELECT 1 FROM prediction WHERE task_id=t.id)
            FROM task t WHERE t.project_id=1 ORDER BY t.id""").fetchall()
    finally:
        con.close()
    frames = []
    for ident,data,result,pred in rows:
        name = Path(unquote(json.loads(data)["image"].split("?d=")[-1])).name
        path = (media/name).resolve()
        if path.parent != media:
            raise ValueError("Unexpected image path")
        boxes = [b["value"] for b in json.loads(result or "[]") if b.get("type")=="rectanglelabels"]
        frames.append((ident,path,boxes,result is not None,pred))
    return frames

def render(frame, size, overlay):
    with Image.open(frame[1]) as src:
        src.thumbnail(size)
        im = src.convert("RGB")
    if overlay:
        draw = ImageDraw.Draw(im)
        for b in frame[2]:
            a = math.radians(b.get("rotation",0))
            x,y,w,h = [b[k]*scale/100 for k,scale in zip(("x","y","width","height"),im.size*2)]
            points = [(x+i*math.cos(a)-j*math.sin(a), y+i*math.sin(a)+j*math.cos(a))
                      for i,j in [(0,0),(w,0),(w,h),(0,h)]]
            color = palette.get(b["rectanglelabels"][0],"white")
            placement = b.get("placement")
            if placement == "on_goal": color = "#39ff52"
            if placement == "uncertain": color = "#ff42ba"
            draw.polygon(points,outline=color,width=2)
    return im

class Studio:
    def __init__(self,root):
        self.root = root
        root.title("RoboCoach  /  Training Studio")
        root.geometry("1120x735")
        root.minsize(880,590)
        bg, panel, mint = "#101820","#1b2936","#78ebbd"
        root.configure(bg=bg)
        def label(parent,text,size=11,color="white"):
            return tk.Label(parent,text=text,bg=bg,fg=color,font=("Segoe UI",size,"bold"))
        top = tk.Frame(root,bg=bg)
        top.pack(fill="x",padx=22,pady=16)
        label(top,"RoboCoach   /   Training Studio",18).pack(side="left")
        self.overlay = tk.BooleanVar(value=True)
        self.action = tk.StringVar(value='Label Studio')
        for title,fn in [("Label Studio",self.edit),("Refresh",self.refresh),("Toggle boxes",self.toggle)]:
            tk.Button(top,text=title,textvariable=self.action if fn==self.edit else None,command=fn,bg=mint if fn==self.edit else panel,
                      fg=bg if fn==self.edit else "white",relief="flat",padx=12,pady=7).pack(side="right",padx=4)
        self.batch = None
        self.busy = False
        self.cancel = threading.Event()
        self.events = queue.Queue()
        self.root.after(150,self.poll)
        bar = tk.Frame(root,bg=panel)
        bar.pack(fill="x",padx=22,pady=(0,14))
        def button(title,fn):
            b = tk.Button(bar,text=title,command=fn,bg=panel,fg="white",relief="flat",padx=10,pady=9)
            b.pack(side="left")
            return b
        button("Replays",lambda:catalog_view.show(self.root,self.import_video))
        button("Tracks",lambda:track_view.show(self.root))
        button("Goals",lambda:goal_review.show(self.root))
        button("Audit",lambda:audit_view.show(self.root))
        button("Coverage",lambda:dataset_view.show(self.root))
        button("Import video",self.import_video)
        button("Pilot",lambda:self.open_batch(None))
        self.batches = ttk.Combobox(bar,width=20,state="readonly",postcommand=self.list_batches)
        self.batches.set("Saved batches")
        self.batches.bind("<<ComboboxSelected>>",lambda e:self.open_batch(self.paths[self.batches.current()]))
        self.batches.pack(side="left",padx=10)
        self.stop = button("Cancel",self.cancel.set)
        self.stop.config(state="disabled")
        self.progress = tk.Label(bar,bg=panel,fg=mint)
        self.progress.pack(side="right",padx=8)
        self.stats = label(root,"",13,mint)
        self.stats.pack(anchor="w",padx=22)
        self.status = label(root,"",10,"#afc2d3")
        self.status.pack(side="bottom",pady=12)
        body = tk.Frame(root,bg=bg)
        body.pack(fill="both",expand=True,padx=22,pady=12)
        self.items = tk.Listbox(body,width=32,bg=panel,fg="white",highlightthickness=0,
            font=("Segoe UI",11),selectbackground="#236457",borderwidth=0,exportselection=False)
        self.items.pack(side="left",fill="y")
        scroll = tk.Scrollbar(body,command=self.items.yview)
        scroll.pack(side="left",fill="y")
        self.items.configure(yscrollcommand=scroll.set)
        self.items.bind("<<ListboxSelect>>",self.show)
        legend = tk.Frame(body,bg=bg)
        legend.pack(side="bottom",pady=8)
        self.legend = {}
        for key,color in palette.items():
            self.legend[key] = label(legend,key,11,color)
            self.legend[key].pack(side="left",padx=10)
        self.canvas = tk.Canvas(body,bg="#091016",highlightthickness=0)
        self.canvas.pack(fill="both",expand=True,padx=(14,0))
        self.timer = None
        self.canvas.bind("<Configure>",self.resize)
        self.refresh()

    def resize(self,event):
        if self.timer: self.root.after_cancel(self.timer)
        self.timer = self.root.after(140,self.show)

    def refresh(self):
        index = self.items.curselection() or (0,)
        if self.batch is None:
            self.frames = read_project()
        else:
            tasks = json.loads((self.batch/"tasks.json").read_text())
            self.review_notes = [t["data"].get("review_note") for t in tasks]
            placements = {}
            sidecar = self.batch/"pins.csv"
            if sidecar.is_file():
                with sidecar.open(newline="",encoding="utf8") as stream:
                    placements = {r["region"]:r["placement"] for r in csv.DictReader(stream)}
            self.frames = [(t["data"].get("source_file") or t["data"]["seconds"], self.batch/Path(t["data"]["image"]).name,
                            [dict(b["value"],placement=placements.get(b.get("id"))) for b in t["predictions"][0]["result"]],False,True) for t in tasks]
        self.items.delete(0,"end")
        for i,p,b,r,pred in self.frames:
            if self.batch and isinstance(i,str):
                self.items.insert("end",Path(i).stem)
                continue
            self.items.insert("end",f"  {i:03}   {p.stem}" if not self.batch else f"  {i:7.2f}s     {len(b)} proposals")
        self.stats.config(text=f"Labeling pilot     /     {len(self.frames)} frames      {sum(f[3] for f in self.frames)} reviewed      {sum(f[4] for f in self.frames)} pre-labeled      {sum(len(f[2]) for f in self.frames):,} saved boxes")
        if self.batch:
            self.stats.config(text=f"Pre-label preview    /    {len(self.frames)} frames     {sum(len(f[2]) for f in self.frames)} proposals     Review before sending")
        if index[0]>=len(self.frames): index = (0,)
        self.items.selection_set(index[0])
        self.items.see(index[0])
        self.show()

    def toggle(self):
        self.overlay.set(not self.overlay.get())
        self.show()

    def show(self,event=None):
        if not self.items.curselection(): return
        f = self.frames[self.items.curselection()[0]]
        w,h = self.canvas.winfo_width(),self.canvas.winfo_height()
        self.canvas.delete("all")
        if min(w,h)<10: return
        self.photo = ImageTk.PhotoImage(render(f,(w,h),self.overlay.get()))
        self.canvas.create_image(w//2,h//2,image=self.photo)
        for key,widget in self.legend.items():
            widget.config(text=f"{key}   {sum(key in b['rectanglelabels'] for b in f[2])}")
        self.status.config(text=f"Task {f[0]}   /   {f[1].name}    •    Read-only preview. Refresh after saving edits.")

        if self.batch:
            if isinstance(f[0],str):
                self.status.config(text=self.review_notes[self.items.curselection()[0]] or f[0],wraplength=820)
                return
            self.status.config(text=f"{f[0]:.2f}s  /  Model predictions only. Review and save in Label Studio.")

            if any(b.get("placement") for b in f[2]):
                self.status.config(text=f"{f[0]:.2f}s  /  AI review     Green = on goal     Cyan = off goal     Pink = uncertain     Placement is provisional")

            note=self.review_notes[self.items.curselection()[0]]
            if note:
                self.status.config(text=f"{f[0]:.2f}s  /  AI draft  /  {note}",wraplength=820)

    def list_batches(self):
        self.paths = sorted((p.parent for p in (Path(__file__).parent/"private").glob("*/tasks.json")),
                            key=lambda p:p.stat().st_mtime,reverse=True)
        self.batches["values"] = [p.name for p in self.paths]

    def open_batch(self,path):
        if self.busy: return
        self.action.set("Send to Label Studio" if path else "Label Studio")
        self.batch = path
        if path:
            meta = path/"source.json"
            if meta.exists() and json.loads(meta.read_text()).get("reserved_event"):
                messagebox.showinfo("Evaluation footage","This batch is reserved for evaluation. Keep it out of training.")
        self.batches.set(path.name if path else "Saved batches")
        self.items.selection_clear(0,"end")
        self.refresh()

    def run_job(self,fn,cancellable):
        self.busy = True
        self.cancel.clear()
        self.stop.config(state="normal" if cancellable else "disabled")
        self.progress.config(text="Starting..." if cancellable else "Connecting to Label Studio...")
        def worker():
            try: self.events.put(("done",fn()))
            except Exception as exc: self.events.put(("error",str(exc)))
        threading.Thread(target=worker,daemon=True).start()

    def poll(self):
        while not self.events.empty():
            kind,value = self.events.get()
            if kind=="progress":
                self.progress.config(text=value)
                continue
            self.busy = False
            self.stop.config(state="disabled")
            self.progress.config(text="")
            if kind=="error": messagebox.showinfo("Training Studio",value)
            elif isinstance(value,Path): self.open_batch(value)
            else:
                self.progress.config(text="Review project ready")
                webbrowser.open(value)
        self.root.after(150,self.poll)

    def import_video(self,candidate=None,path=None):
        if self.busy: return
        path = path or filedialog.askopenfilename(filetypes=[("Videos","*.mp4 *.webm *.avi *.mov *.mkv")])
        if not path: return
        count = simpledialog.askinteger("Frame selection","Maximum frames to review",initialvalue=12,minvalue=1,maxvalue=30)
        if not count: return
        def job():
            from pipeline import process
            return process(Path(path),count,lambda msg:self.events.put(("progress",msg)),self.cancel,candidate=candidate)
        self.run_job(job,True)

    def edit(self):
        if self.busy: return
        if self.batch:
            password = simpledialog.askstring("Send to local Label Studio",
                "Create or reopen a separate review project for this batch.\nPassword for robocoach-pilot@localhost (not saved)",show="*")
            if password:
                def job():
                    from bridge import send
                    return send(self.batch,password)
                self.run_job(job,False)
            return
        task = self.frames[self.items.curselection()[0]][0]
        deadline = time.monotonic()+75
        def check(first=False):
            try:
                with urllib.request.urlopen(url+"/user/login/",timeout=.6) as page:
                    if b"label studio" not in page.read().lower():
                        self.status.config(text="Another service is using port 8080.")
                        return
                webbrowser.open(url+f"/projects/1/data?task={task}")
                self.status.config(text="Opened Label Studio. Refresh after saving edits.")
                return
            except OSError:
                if first:
                    subprocess.Popen(["powershell.exe","-NoProfile","-File",str(work/"Start-RoboCoach-LabelStudio.ps1")],creationflags=subprocess.CREATE_NO_WINDOW)
                self.status.config(text="Starting Label Studio…" )
                if time.monotonic()<deadline: self.root.after(1200,check)
                else: self.status.config(text="Launch timed out. Check the original Label Studio launcher.")
        check(True)

if __name__=="__main__":
    root = tk.Tk()
    app = Studio(root)
    if "--test" in sys.argv:
        root.update()
        app.toggle()
        app.refresh()
        print(len(app.frames),app.stats.cget("text"),set(b["rectanglelabels"][0] for f in app.frames for b in f[2]))
        assert app.photo.width()>100
        root.destroy()
    else: root.mainloop()
