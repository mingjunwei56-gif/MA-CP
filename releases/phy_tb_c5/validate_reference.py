"""Compile original segmentation functions as an independent reference harness."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
from tb_reference import segment,decode_reference,ECR


def function(source,signature):
    start=source.index(signature);brace=source.index('{',start);depth=1;end=brace+1
    while depth:
        depth+=(source[end]=='{')-(source[end]=='}');end+=1
    return source[start:end]


def main():
    p=argparse.ArgumentParser();p.add_argument('--budget-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    if a.output_dir.exists():raise FileExistsError(a.output_dir)
    compiler=shutil.which('g++') or shutil.which('clang++')
    if compiler is None:raise RuntimeError('C++ reference compiler unavailable; no packages installed')
    here=Path(__file__).resolve().parent;ref=here.parent/'phy_reference_c4'
    source_path=ref/'reference/nr-eesm-error-model.cc';source=source_path.read_text(encoding='utf8')
    bg=function(source,'NrEesmErrorModel::GraphType\nNrEesmErrorModel::GetBaseGraphType')
    seg=function(source,'std::pair<uint32_t, uint32_t>\nNrEesmErrorModel::CodeBlockSegmentation')
    lifting=re.search(r'static const std::vector<uint16_t> LiftingSizeTableBG = \{.*?\};',source,re.S)[0]
    code='''// CTTC original routine excerpts GPL-2.0-only, see source snapshot notices.
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cassert>
#include <iostream>
#define NS_ASSERT(x) assert(x)
#define NS_LOG_INFO(...) do {} while(0)
class NrEesmErrorModel { public: enum GraphType {FIRST,SECOND};
std::vector<double> ecr={'''+','.join(repr(r) for r in ECR)+'''};
const std::vector<double>* GetMcsEcrTable() const {return &ecr;}
GraphType GetBaseGraphType(uint32_t,uint8_t) const;
std::pair<uint32_t,uint32_t> CodeBlockSegmentation(uint32_t,GraphType) const;
};
'''+lifting+'\n'+bg+'\n'+seg+'''
int main(){NrEesmErrorModel e; unsigned bytes,mcs;
while(std::cin>>bytes>>mcs){auto bg=e.GetBaseGraphType(bytes*8,mcs);
auto cb=e.CodeBlockSegmentation(bytes*8+24,bg);
std::cout<<(bg==NrEesmErrorModel::FIRST?1:2)<<" "<<cb.first<<" "<<cb.second<<"\\n";}}
'''
    a.output_dir.mkdir(parents=True);cpp=a.output_dir/'reference_harness.cc';cpp.write_text(code,encoding='utf8')
    binary=(a.output_dir/'reference_harness').resolve()
    build=subprocess.run([compiler,'-std=c++17',str(cpp),'-o',str(binary)],capture_output=True,text=True)
    if build.returncode:raise RuntimeError('Reference harness compilation failed: '+build.stderr)
    sizes=(1,16,36,37,64,256,477,478,1024,1053,1054,4096)
    cases=[(b,m) for b in sizes for m in (0,10,20,28)]
    output=subprocess.run([str(binary)],input=''.join(f'{b} {m}\n' for b,m in cases),capture_output=True,text=True,check=True).stdout.splitlines()
    if len(output)!=len(cases):raise AssertionError('Harness output size')
    for (b,m),line in zip(cases,output):
        d=segment(b,m)
        if list(map(int,line.split()))!=[d['bg'],d['cb_bits'],d['cb_count']]:raise AssertionError(('Reference mismatch',b,m))
    curves=json.loads((ref/'curves.json').read_text())['curves']
    path=a.budget_dir/'link_budgets.jsonl';rows=[json.loads(s) for s in path.read_text(encoding='utf8').splitlines() if s.strip()]
    results=[]
    for row in rows:
        for size in (256,1024,4096):
            for mcs in (10,20):
                results.append(dict(frame=row['frame'],assumed_condition=row['assumed_condition'],tb_payload_bytes=size,mcs=mcs,
                    **decode_reference(size,mcs,row['noise_limited_snr_db'],curves)))
    summary=dict(schema='nr-tb-reference-audit-v1',compiled_segmentation_cases=len(cases),compiler=compiler,
        tb_payload_byte_cases=[256,1024,4096],mcs_cases=[10,20],conditional_results=len(results),
        source_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        scope='Pinned 5G-LENA reference behavior; compiled original BG/segmentation excerpts matched Python. Lookup/CB aggregation not independently compiled here. Synthetic TB inputs, not scheduler-derived TBS or UDP mapping; no HARQ, PC5 validation, packet/rate/AP integration.')
    (a.output_dir/'result.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    (a.output_dir/'tb_reference.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in results),encoding='utf8')
    print('compiled_BG_segmentation_cases:',len(cases),'PASS')
    for size in (256,1024,4096):
        d=segment(size,10);print('reference_TB_bytes:',size,'BG:',d['bg'],'CB_count:',d['cb_count'],'CB_bits:',d['cb_bits'])
    print('scheduler_TBS/UDP_mapping: not_connected; PC5_validated: False')
    print('TB_REFERENCE_AUDIT_OK',a.output_dir/'result.json')


if __name__=='__main__':main()
