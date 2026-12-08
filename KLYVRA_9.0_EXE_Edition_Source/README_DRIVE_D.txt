Run KLYVRA.bat from an extracted folder on D:. Runtime: D:\KLYVRA_Runtime.
Initial free space threshold: 40 GB; more may be needed for models. Models download on demand.
Quit any running Ollama server before launching. Existing models are not moved or deleted.
Official portable Ollama ZIP replaces the failing EXE installer. Download is HTTPS; no pinned checksum.
Logs: D:\KLYVRA_Runtime\install.log. Windows and live downloads not tested here.
Some Windows system files and application settings can still use C:. Node.js remains separate.

Folder access fix: if automatic candidates fail, select a writable parent folder on D: in the folder dialog. The installer creates KLYVRA_Runtime inside it. If selection fails or is cancelled, it offers UAC elevation. No ACL or ownership changes are made. The selected runtime path is stored in %LOCALAPPDATA%\KLYVRA\runtime-path.txt. Delete that file to reset the saved path. If UAC uses a different administrator account, its profile may store a separate setting. Windows execution has not been tested in this Linux environment.
