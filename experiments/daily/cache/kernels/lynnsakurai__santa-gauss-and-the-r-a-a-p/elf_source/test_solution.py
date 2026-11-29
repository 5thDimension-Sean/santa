import io
import json
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch
import subprocess
from core import Puzzle, validate_program, parse_submission
from experiment import fingerprint, run_one
from runtime import select, export


def local_binary(name):
    root=Path(__file__).resolve().parent
    kind={'shared_factors':'scaffold','factor_cone_v2':'factor',
          'residue_cone':'residue','exact_four_new':'bridge','graph_search':'graph'}[name]
    direct=root/name
    return direct if direct.exists() else root.parent/('elf_'+kind)


class Tests(unittest.TestCase):
    def test_csv_recovery_without_checkpoint(self):
        from runtime import run
        ps={f'scored_{i:04d}':Puzzle(f'scored_{i:04d}',(3,),(6,),10) for i in range(1,1001)}
        old={pid:[['/',0,0,1],['+',0,0,0]] for pid in ps}
        recovered=dict(old);recovered['scored_0001']=[['+',0,0,0]]
        provenance={pid:'test' for pid in ps}
        payload={'puzzles':[asdict(p) for p in ps.values()],'programs':old,
                 'donors':{},'provenance':provenance,'baseline_report':{'total_instructions':2000}}
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder);source=out/'source';source.mkdir()
            export(out,ps,recovered,provenance)
            self.assertFalse((out/'frontier_checkpoint.json.gz').exists())
            with redirect_stdout(io.StringIO()):report=run(payload,out,source,mode='verify')
            self.assertEqual(report['total_instructions'],1999)

    def test_joint_scaffold_rebuilds_private_intermediates(self):
        from scaffold import improve
        binary=local_binary('shared_factors')
        if not binary.exists():self.skipTest('Local shared-factor binary not compiled')
        p=Puzzle('joint',(1001,1003,1,2,3,5),(2008007,3012008),10000000)
        old=[]
        for t in p.targets:
            at=2
            for bit in bin(t)[3:]:
                old.append(['+',at,at,6]);at=6
                if bit=='1':old.append(['+',6,2,6])
        new,info=improve(p,old,binary,seconds=5,extent=3)
        validate_program(p,new);self.assertEqual(len(old),65);self.assertEqual(len(new),5)
        self.assertEqual(info['changes'][-1]['factor'],1004003)

    def test_out_of_bounds_shift_is_not_an_arithmetic_action(self):
        from scaffold import improve
        p=Puzzle('bounds',(1,),(97,98),100);old=[]
        for t in p.targets:
            at=0
            for bit in bin(t)[3:]:
                old.append(['+',at,at,1]);at=1
                if bit=='1':old.append(['+',1,0,1])
        with patch('scaffold.discover',return_value=[(51,[(97,2,-5),(98,2,-4)])]):
            new,info=improve(p,old,'unused')
        validate_program(p,new);self.assertEqual(new,old)

    def test_scaffold_duplicate_target_versions(self):
        from scaffold import improve
        p=Puzzle('duplicate',(2,3),(6,12),100)
        # The first 6 covers the target; a later version feeds the target 12.
        old=[['*',0,1,2],['+',1,1,3],['+',3,3,4]]
        with patch('scaffold.discover',return_value=[(3,[(6,2,0),(12,4,0)])]):
            new,info=improve(p,old,'unused')
        validate_program(p,new);self.assertLessEqual(len(new),len(old))

    @staticmethod
    def control_program():
        p=Puzzle('control',(7,11,13,1),(371,),10000)
        code=[];slot=3
        for bit in bin(371)[3:]:
            code.append(['+',slot,slot,4]);slot=4
            if bit=='1':code.append(['+',slot,3,4])
        return p,code

    def test_unused_initial_values_are_available(self):
        from deep3 import queries
        p,code=self.control_program()
        _,_,_,qs=queries(p,code,5)
        self.assertTrue(qs)
        for _,allowed in qs:self.assertTrue(set(range(4)).issubset(allowed))

    def test_factor_and_residue_positive_control(self):
        from factor_search import search
        p,code=self.control_program();validate_program(p,code)
        for name in ('factor_cone_v2','residue_cone'):
            binary=local_binary(name)
            if not binary.exists():self.skipTest('Local factor/residue engines not compiled')
            new,info=search(p,code,binary,offset_width=64,min_cone=5)
            self.assertEqual(len(new),4);validate_program(p,new)

    def test_measured_factor_identity(self):
        self.assertEqual((313*2036)*(1870*64711+1306544)+587393991800235,665342137136787)

    def test_deadline_retains_incumbent(self):
        from worker import work
        code=[['+',0,0,0]]
        req={'puzzle':{'id':'x','starting_values':[3],'targets':[6],'value_limit':10,'registers':48},
             'program':code,'seed':1,'rounds':2,'kind':'graph','seconds':3,'polisher':'unused'}
        with patch('worker.run_one',side_effect=subprocess.TimeoutExpired('test',.01)):
            result=work(req)
        self.assertTrue(result['timed_out']);self.assertEqual(result['program'],code)

    def test_lossless_tape_packing(self):
        from packing import pack_tape,unpack_tape
        tape=[['+',0,0,47],['-',47,0,46],['*',46,47,0],['/',0,46,0]]
        self.assertEqual(unpack_tape(pack_tape(tape)),tape)
    def test_illegal_operations(self):
        p=Puzzle('x',(3,2),(1,),10)
        for c in ([['+',0,47,1]],[['+',True,0,2]],[['+',0.0,0,2]],
                  [['/',0,1,2]],[['-',0,0,2]],[['-',1,0,2]],
                  [['+',0,0,48]],[['*',0,0,2],['+',2,2,2]],[],
                  [['/',0,0,2]]*4097,[['^',0,0,1]]):
            with self.assertRaises(ValueError): validate_program(p,c)
        with self.assertRaises(ValueError): validate_program(p,[['/',0,0,2]],serialized=' '*131073)

    def test_alias_and_historical_targets(self):
        validate_program(Puzzle('x',(3,),(3,6,36),36),[['+',0,0,0],['*',0,0,0]])
        validate_program(Puzzle('x',(2,3),(2,3),3),[])

    def test_exact_large_values(self):
        a=999999999999999989
        validate_program(Puzzle('x',(a,1),(a+1,),a+1),[['+',0,1,0]])
        with self.assertRaises(ValueError):
            validate_program(Puzzle('x',(a,2),(a//2,),a),[['/',0,1,0]])

    def test_csv_duplicates_and_schema(self):
        for s in ('program,id\n[],x\n','id,program\nx,[]\nx,[]\n','id,program\nx,[],extra\n'):
            with self.assertRaises(ValueError): parse_submission(io.StringIO(s))

    def test_canonical_selection(self):
        p=Puzzle('x',(2,3),(10,),100)
        a=[['+',0,1,2],['+',2,2,3]]
        same=[['+',1,0,47],['+',47,47,46]]
        b=[['*',0,0,2],['+',2,1,3],['+',3,1,4]]
        self.assertEqual(fingerprint(p,a),fingerprint(p,same))
        self.assertEqual(select(p,a,[a,same,b,b]),[b])

    def test_new_helper_positive_control(self):
        try: from joint_search import search
        except ImportError: self.skipTest('Optional SciPy not installed')
        p=Puzzle('x',(3,1),(36,37),100)
        old=[['*',0,0,2],['+',0,1,3],['*',2,3,4],['+',4,1,5]]
        for ordered in (False,True):
            new,info=search(p,[old],3,32,ordered=ordered)
            self.assertEqual(len(new),3);validate_program(p,new)
            self.assertEqual(info['new_helpers_used'],[6])

    def test_synthesis_positive_control(self):
        from deep3 import search
        binary=local_binary('exact_four_new')
        if not binary.exists(): self.skipTest('Local C++ synthesis binary not built')
        p=Puzzle('x',(3,1),(37,),100)
        old=[['*',0,0,2],['+',0,1,3],['*',2,3,4],['+',4,1,5]]
        new,changes=search(p,old,binary,depth=3)
        self.assertLess(len(new),len(old));validate_program(p,new)

    def test_cpp_randomized_replay(self):
        binary=local_binary('graph_search')
        if not binary.exists(): self.skipTest('Local C++ graph binary not built')
        rng=random.Random(197)
        for i in range(20):
            starts=(rng.randrange(2,9),rng.randrange(2,9)); regs=list(starts)+[None]*46
            code=[]; values=list(starts)
            for step in range(12):
                active=[j for j,v in enumerate(regs) if v is not None]
                a,b=rng.choice(active),rng.choice(active);op=rng.choice(('+','*'))
                z=regs[a]+regs[b] if op=='+' else regs[a]*regs[b]
                if z>100000: continue
                dst=rng.randrange(12);code.append([op,a,b,dst]);regs[dst]=z;values.append(z)
            p=Puzzle(str(i),starts,tuple(rng.sample(values,min(5,len(values)))),100000)
            new,info=run_one(binary,p,[code],20,100+i,4)
            validate_program(p,new);self.assertLessEqual(len(new),len(code))
            for c in info['plateaus']:validate_program(p,c)

if __name__=='__main__':unittest.main(verbosity=2)
