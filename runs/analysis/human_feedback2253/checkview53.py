from pathlib import Path
import subprocess,tempfile
T=Path(__file__).resolve().parent
file=T/'review/实战复盘.html'
s=file.read_text(encoding='utf8')
test='''<script>
const chk=(test,str)=>{if(!test)throw Error(str)}
const count=()=>$('body').children.length
chk(count()===2,'example')
chk($('detail').textContent.includes('240.9'),'time')
$('body').children[1].click()
chk($('detail').textContent.includes('12034'),'case')
reset(1);chk(count()===127 && $('metrics').textContent.includes('37'),'path')
reset(4);chk(count()===2302,'all')
$('out').value='verified_recovery';draw();chk(count()===274,'verified')
$('who').value='human';draw();chk(count()===188,'human')
reset(0);document.title='PASS 2302'
</script>'''
with tempfile.TemporaryDirectory(dir=T)as directory:
    folder=Path(directory)
    tmp=folder/'test.html'
    tmp.write_text(s.replace('</html>',test+'</html>'),encoding='utf8')
    exe=Path(r'C:\Program Files\Google\Chrome\Application\chrome.exe')
    r=subprocess.run([str(exe),'--headless','--disable-gpu','--disable-extensions','--disable-background-networking','--no-first-run','--no-default-browser-check','--no-proxy-server','--user-data-dir='+str(folder/'session'),'--dump-dom',tmp.as_uri()],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=45,creationflags=subprocess.CREATE_NO_WINDOW)
    assert r.returncode==0 and b'<title>PASS 2302</title>'in r.stdout,(r.returncode,r.stderr[-650:])
    print('PASS 2302. First two examples, filters, click and roll-punish totals verified.')
