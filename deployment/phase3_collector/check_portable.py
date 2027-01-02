"""Portable runtime check. No visible window, game, operating-system input or network."""
import sys
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
import player_panel as panel
from pvpbot2.duel_target import DuelTarget
from pvpbot.memory.elden_ring import EldenRingMemoryReader
import pymem
from duel_data import Record, save_local, read_local, preview_stats

def main():
    root=Path.cwd().resolve()
    assert Path(panel.__file__).resolve().parent==root/"app"
    assert Path(pymem.__file__).resolve().is_relative_to(root/"runtime")
    assert all(Path(p).resolve().is_relative_to(root) for p in sys.path)
    assert sys.flags.isolated and sys.flags.no_site
    assert not any(p.name.lower() in ("_socket.pyd","_ssl.pyd") for p in (root/"runtime"/"DLLs").iterdir())
    verify_ui(root)

def verify_ui(root=None):
    with TemporaryDirectory(dir=root)as tmp:
        folder=Path(tmp)/panel.DATA_FOLDER
        win=panel.tk.Tk()
        win.withdraw()
        app=panel.Panel(win,folder)
        win.update_idletasks()
        footer=next(w for w in win.winfo_children() if isinstance(w,panel.tk.Label)
                    and "@qq.com" in w.cget("text"))
        assert ("Optional" if panel.ui.english else "自愿提交") in footer.cget("text")
        assert not app.busy and app.worker is None and not folder.exists()
        assert "配对码" not in app.status.cget("text")
        assert not hasattr(app,"codebox") and not hasattr(app,"numbox")
        rec=Record("ABC123",42)
        slot=dict(hp=1200,max_hp=2000,position_x=1,position_z=2,valid=True)
        rec.frame(0,230,[slot,slot])
        rec.poll(350,["light"])
        old=Path(tmp)/"recordings"
        src=save_local(rec.finish(400,"manual"),old)
        assert preview_stats(read_local(src))==dict(first=[1200,1200],last=[1200,1200],
                                                   terminal=None,timed=0,presses={"light":1})
        app.reload()
        assert app.selected()==[src]
        panel.filedialog.askdirectory=lambda *a,**kw: tmp
        app.export()
        with zipfile.ZipFile(Path(tmp)/"ABC123_player.zip") as z:
            assert z.namelist()==["ABC123_R0042_player.jsonl.gz"]
        new=[]
        for n in (1,2):
            second=Record("PLAYER123456",n)
            second.frame(0,230,[slot,slot])
            second.poll(350,["guard"])
            new.append(save_local(second.finish(400,"manual"),folder))
        app.reload()
        assert len(app.records)==2 and set(app.selected())==set(new)
        app.tree.selection_set(app.tree.get_children())
        app.export()
        with zipfile.ZipFile(Path(tmp)/"PLAYER123456_player.zip") as z:
            assert len(z.namelist())==2
        assert "同名跳过 1 个" in app.status.source_text
        panel.messagebox.askyesno=lambda *a,**kw: True
        app.remove()
        assert src.exists() and all(f.exists() for f in new)
        app.tree.selection_set(next(k for k,v in app.records.items() if set(v)==set(new)))
        app.remove()
        assert src.exists() and len(app.records)==1 and not any(f.exists() for f in new)
        print("Packaged UI verified",win.winfo_reqwidth(),win.winfo_reqheight())
        app.close()
if __name__=="__main__":main()
