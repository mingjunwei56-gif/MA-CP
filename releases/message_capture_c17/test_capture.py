import ast
import unittest
from capture_messages import ROOT,replay_argv

class ReplayTests(unittest.TestCase):
    def test_flags_match_unchanged_b11_parser(self):
        source=ROOT/'releases/general_comm_acceptance_b11/evaluate_acceptance.py'
        tree=ast.parse(source.read_text())
        flags={arg.value for node in ast.walk(tree) if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='add_argument' for arg in node.args if isinstance(arg,ast.Constant) and isinstance(arg.value,str) and arg.value.startswith('--')}
        keys=['upstream_root','model_dir','epoch','frames','output_dir','reference_result','udp_datagram_bytes','udp_safety_timeout_s','frame_period_ms','deadline_ms','budget_factor','case','retry_timeout_ms','max_attempts']
        argv=replay_argv(source,{k:'fixture' for k in keys})
        self.assertEqual(set(argv[1::2]),flags)
    def test_path_and_values_not_shell_split(self):
        argv=replay_argv('entry.py',dict(model_dir='path with spaces',case='clean'))
        self.assertEqual(argv,['entry.py','--model_dir','path with spaces','--case','clean'])

if __name__=='__main__':unittest.main()
