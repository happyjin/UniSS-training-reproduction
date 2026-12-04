"""talker_worker.py of qabc_v10 with the claims folder moved to /dev/shm (the v10 one is on the read-only S3 mount).
Same arguments as reports/qabc_v10/talker_worker.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qabc_v10"))
import talker_worker as tw  # noqa: E402

tw.CLAIMS = Path("/dev/shm/qabc_v19_la2bw_b/claims")
if __name__ == "__main__":   # vLLM's spawned engine re-imports this file: it must not run main() again
    tw.main()
