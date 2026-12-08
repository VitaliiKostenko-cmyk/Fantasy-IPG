import unittest
from unittest.mock import patch, Mock
from ollama_setup import ensure_server
class SetupTests(unittest.TestCase):
    def test_running(self):
        with patch('ollama_setup.subprocess.Popen') as p:
            self.assertEqual(ensure_server(Mock(return_value={'models':[]}), print), {'models':[]}); p.assert_not_called()
    def test_start(self):
        with patch('ollama_setup.find_ollama',return_value='ollama.exe'), patch('ollama_setup.subprocess.Popen') as p:
            self.assertEqual(ensure_server(Mock(side_effect=[OSError(),{'models':[]}]),print),{'models':[]}); self.assertEqual(p.call_args.args[0],['ollama.exe','serve'])
    def test_missing(self):
        with patch('ollama_setup.find_ollama',return_value=None):
            with self.assertRaises(RuntimeError): ensure_server(Mock(side_effect=OSError()),print)
