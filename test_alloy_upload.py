from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from alloy import storage
from mcap.writer import Writer
from movement_automation.config import ALLOY_PREFIX
if __name__ == "__main__":
    path = f"{ALLOY_PREFIX}/smoke-{uuid4().hex}"
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        writer = Writer(str(folder / "dummy.mcap"))
        writer.start()
        writer.finish()
        (folder / "run_metadata.json").write_text('{"plan": {}, "metrics": {}}')
        with storage.connect() as store:
            result = store.upload_folder(folder, path=path)
            remote = {f.key: f.size for f in store.list_files(path=path)}
        if remote != {f.key: f.size for f in result.files}:
            raise RuntimeError(f"Remote file verification failed for {path}")
        print(f"Verified {len(remote)} files at {path}")
