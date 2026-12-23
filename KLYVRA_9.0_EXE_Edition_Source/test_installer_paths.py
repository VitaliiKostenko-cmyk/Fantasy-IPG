from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent

class InstallerPathTests(unittest.TestCase):
    def test_default_does_not_reuse_stale_path(self):
        setup = (ROOT / 'packaging/KLYVRA.iss').read_text(encoding='utf-8-sig')
        self.assertIn(r'DefaultDirName={localappdata}\Programs\KLYVRA', setup)
        self.assertIn('UsePreviousAppDir=no', setup)
        self.assertIn('DisableDirPage=no', setup)
        self.assertIn('PrivilegesRequired=lowest', setup)
        self.assertIn('CheckWritableFolder', setup)
        self.assertIn('PrepareToInstall', setup)
        self.assertIn("FmtMessage(CustomMessage('UseFallback'), [Alternate])", setup)
        self.assertIn('WizardForm.DirEdit.Text := Alternate', setup)
        self.assertIn('MB_YESNO', setup)

    def test_runtime_allows_other_local_disks(self):
        script = (ROOT / 'START_WINDOWS.ps1').read_text(encoding='utf-8-sig')
        self.assertIn('FolderBrowserDialog', script)
        self.assertIn('[IO.DriveInfo]::new', script)
        self.assertIn('AvailableFreeSpace', script)
        self.assertIn('CheckPathsOnly', script)
        self.assertNotIn('-Verb RunAs', script)
        self.assertNotIn('icacls', script.lower())

    def test_windows_regression_covers_stale_entry(self):
        build = (ROOT / 'packaging/build.ps1').read_text()
        self.assertIn('Inno Setup: App Path', build)
        self.assertIn('Default install did not bypass stale registry path', build)
        self.assertIn('Runtime path probe accepted an unusable folder', build)
        self.assertIn('Installer accepted unusable explicit destination', build)

if __name__ == '__main__':
    unittest.main()
