# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_t5_bench_v2.py --project-root D:\myproject
import sys as _bdma_sys
from pathlib import Path as _BDMA_Path
for _bdma_parent in _BDMA_Path(__file__).resolve().parents:
    if (_bdma_parent / '_bdma_paths.py').is_file():
        _bdma_sys.path.insert(0, str(_bdma_parent))
        break
import _bdma_paths
import sys
for p in [_bdma_paths.path(r"D:\myproject"), _bdma_paths.path(r"D:\myproject\scripts"), _bdma_paths.path(r"D:\myproject\scripts\v3_revision")]:
    if p not in sys.path: sys.path.insert(0, p)
sys.dont_write_bytecode = True
from phase9_common import *
from phase9_exact_v2 import *
import argparse,subprocess,platform,ctypes,traceback
DEST=OUT/'T5_runtime'; PY=ROOT/'venv_scratch_6i1/Scripts/python.exe'; B=10000


class Counters(ctypes.Structure):
    _fields_=[('cb',ctypes.c_ulong),('PageFaultCount',ctypes.c_ulong),('PeakWorkingSetSize',ctypes.c_size_t),('WorkingSetSize',ctypes.c_size_t),('QuotaPeakPagedPoolUsage',ctypes.c_size_t),('QuotaPagedPoolUsage',ctypes.c_size_t),('QuotaPeakNonPagedPoolUsage',ctypes.c_size_t),('QuotaNonPagedPoolUsage',ctypes.c_size_t),('PagefileUsage',ctypes.c_size_t),('PeakPagefileUsage',ctypes.c_size_t)]


def memory():
    kernel=ctypes.windll.kernel32; kernel.GetCurrentProcess.restype=ctypes.c_void_p
    api=ctypes.windll.psapi.GetProcessMemoryInfo; api.argtypes=[ctypes.c_void_p,ctypes.POINTER(Counters),ctypes.c_ulong]; api.restype=ctypes.c_int
    c=Counters(); c.cb=ctypes.sizeof(c)
    if not api(kernel.GetCurrentProcess(),ctypes.byref(c),c.cb): raise ctypes.WinError()
    assert c.PeakWorkingSetSize>0
    return int(c.PeakWorkingSetSize)


def worker(which,n,method):
    original=ROOT/('outputs_v3/phase5/T2_attr_panel/checkpoints/acs_pums__mst__eps1.0__seed11__DIS.npz' if which=='acs_binary' else 'outputs_v3/phase5/T2_attr_panel/checkpoints/uci_dropout__mst__eps1.0__seed11__Nacionality.npz'); a=arrays(original,['S','correct','member']); m=a['member'].astype(bool); derived=seed('T5_profile',which,n); rng=np.random.default_rng(derived); im=rng.choice(np.flatnonzero(m),n,replace=True); ix=rng.choice(np.flatnonzero(~m),n,replace=True); S=np.r_[a['S'][im],a['S'][ix]]; correct=np.r_[a['correct'][im],a['correct'][ix]]; member=np.arange(2*n)<n; counts=profile(S,correct,member); rows=parameters(counts); observed=sum(float(r['a'])*int(correct[member & (S==k)].sum())+float(r['b']) for k,r in zip(np.unique(S),rows)); rng=np.random.default_rng(seed('T5_calibration',which,n,method)); baseline=memory(); start=time.perf_counter(); status='COMPUTED'; number=0
    if method=='naive_record_permutation':
        draws=np.empty(B); classes=[np.flatnonzero(S==k) for k in np.unique(S)]
        for b in range(B):
            value=0.
            for ix,r in zip(classes,rows):
                selected=rng.permutation(ix)[:r['m']]; H=int(correct[selected].sum()); value+=float(r['a'])*H+float(r['b'])
            draws[b]=value; number=b+1
            if time.perf_counter()-start>1800:
                draws=draws[:number]; status='NOT COMPUTED: naive run exceeded 30min; partial draws and elapsed time retained'; break
        p=(1+np.count_nonzero((draws>observed)|np.isclose(draws,observed,atol=1e-12,rtol=0)))/(len(draws)+1); tau=float(np.quantile(draws,.95)); mean=float(draws.mean()); variance=float(draws.var(ddof=1)); support_error=0.; p_lower=p_upper=p
    elif method=='hypergeometric_MC':
        draws=hyper_mc(counts,B,rng); number=B; p=(1+np.count_nonzero((draws>observed)|np.isclose(draws,observed,atol=1e-12,rtol=0)))/(B+1); tau=float(np.quantile(draws,.95)); mean=float(draws.mean()); variance=float(draws.var(ddof=1)); support_error=0.; p_lower=p_upper=p
    else:
        d=distribution(counts); r=result(d,observed); p=r['p_upper']; p_lower=r['p_lower']; p_upper=r['p_upper']; tau=r['tau05']; mean=d['mean']; variance=d['variance']; support_error=d['error']
    seconds=time.perf_counter()-start; theoretical_mean=sum(r['mean'] for r in rows); theoretical_variance=sum(r['variance'] for r in rows); answer={'profile':which,'n_per_side':n,'method':method,'seconds':seconds,'peak_working_set_bytes':memory(),'baseline_peak_working_set_bytes':baseline,'incremental_peak_bytes':max(0,memory()-baseline),'p':p,'p_lower':p_lower,'p_upper':p_upper,'tau05':tau,'null_mean':mean,'null_variance':variance,'theoretical_mean':theoretical_mean,'theoretical_variance':theoretical_variance,'support_error':support_error,'B_completed':number,'B_requested':0 if method=='exact_convolution' else B,'status':status,'observed':observed,'profile_seed':derived,'calibration_seed':seed('T5_calibration',which,n,method),'master_seed':MASTER,'source':str(original)}; jout(answer,DEST/f'{which}_{n}_{method}.json'); print(answer,flush=True)


def main():
    hardware=subprocess.run(['powershell','-NoProfile','-Command',"$cpu=Get-CimInstance Win32_Processor; $ram=Get-CimInstance Win32_ComputerSystem; [pscustomobject]@{CPU=$cpu.Name;Cores=$cpu.NumberOfCores;LogicalProcessors=$cpu.NumberOfLogicalProcessors;RAMBytes=$ram.TotalPhysicalMemory}|ConvertTo-Json -Compress"],capture_output=True,text=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)); jout({'hardware':json.loads(hardware.stdout),'platform':platform.platform(),'numpy':np.__version__,'python':sys.version},DEST/'HARDWARE.json'); logs=DEST/'logs'; logs.mkdir(exist_ok=True)
    for which in ['acs_binary','dropout_rare']:
        naive_stopped=False
        for n in [1000,10000,100000,1000000]:
            for method in ['naive_record_permutation','hypergeometric_MC','exact_convolution']:
                done=DEST/f'{which}_{n}_{method}.json'
                if done.exists():
                    if method=='naive_record_permutation' and readj(done)['status']!='COMPUTED': naive_stopped=True
                    continue
                if naive_stopped and method=='naive_record_permutation':
                    jout({'profile':which,'n_per_side':n,'method':method,'status':'NOT COMPUTED: preceding naive run exceeded its 30min cap'},done); continue
                log=fresh(logs/f'{which}_{n}_{method}.log')
                with log.open('x',encoding='utf-8') as out:
                    try: p=subprocess.run([str(PY),'-I','-B',str(Path(__file__).resolve()),'--profile',which,'--n',str(n),'--method',method],cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,timeout=1830 if method=='naive_record_permutation' else 1800,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)); rc=p.returncode
                    except subprocess.TimeoutExpired: rc=-1
                if rc:
                    jout({'profile':which,'n_per_side':n,'method':method,'status':'NOT COMPUTED','reason':f'Worker exit {rc}; see {log}'},done)
                    if method=='naive_record_permutation': naive_stopped=True
    rows=[]
    for p in DEST.glob('*.json'):
        r=readj(p)
        if 'method' in r: rows.append(r)
    result=pd.DataFrame(rows); cout(result,DEST/'T5_runtime.csv'); comparison=[]
    for (which,n),g in result.groupby(['profile','n_per_side']):
        g=g[g.status=='COMPUTED']; exact=g[g.method=='exact_convolution']
        if not len(exact): continue
        r=exact.iloc[0]
        for q in g[g.method!='exact_convolution'].itertuples():
            se=math.sqrt(max(1e-12,q.p*(1-q.p))/q.B_completed); comparison.append({'profile':which,'n_per_side':n,'method':q.method,'p_inside_exact_interval_plus_4MCSE':r.p_lower-4*se-1/q.B_completed<=q.p<=r.p_upper+4*se+1/q.B_completed,'MC_mean_within_4SE':abs(q.null_mean-r.null_mean)<=4*math.sqrt(r.null_variance/q.B_completed)+1e-12,'p_abs_difference_from_upper':abs(q.p-r.p_upper),'MCSE':se})
    comparison=pd.DataFrame(comparison); cout(comparison,DEST/'T5_agreement.csv'); mout('# T9.5 computational scaling\n\nSource profiles are fixed-denominator attribute-only ACS DIS and dropout Nacionality cells; members/nonmembers are separately resampled with replacement to each benchmark size. Calibration methods act on the identical generated outcome vectors and observed statistic. Naive permutations preserve class counts and genuinely permute individual record indices. All stochastic benchmarks use B=10000; runs that do not finish within 30min are explicitly incomplete.\n\n'+table(result)+'\n\nAgreement checks (Monte Carlo tolerances, not equality of random estimates):\n\n'+table(comparison)+'\n\nPeak memory is the isolated worker process peak working set, with post-input baseline separately reported; incremental peak is the excess of those peaks, not a sampled allocation trace. Hardware: HARDWARE.json. Exact convolution includes its support construction and p/tau computation; the resampling/preparation time is excluded for every method. Fine-grid cases retain the deterministic support/p bounds from T9.1.\n',DEST/'T5_summary.md'); print('T5_FINISHED',flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--profile'); ap.add_argument('--n',type=int); ap.add_argument('--method'); a=ap.parse_args()
    if a.profile: worker(a.profile,a.n,a.method)
    else: main()
