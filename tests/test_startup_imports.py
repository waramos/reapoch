"""What starting `tt` imports: every start builds the parser of every command."""

from __future__ import annotations

import os
import subprocess
import sys


def test_building_the_parser_imports_no_network_code_and_no_report(tmp_path):
    # The network code of `tt price`, `tt grid` and `tt region`, and the report package
    # that `tt compare` and `tt report` use, are imported when one of those commands runs.
    probe = (
        "import sys\n"
        "from training_tracker.launcher import cli\n"
        "cli.build_parser()\n"
        "unwanted = ('urllib.request', 'http.client', 'ssl', 'training_tracker.report')\n"
        "print(sorted(name for name in unwanted if name in sys.modules))\n"
    )
    env = {**os.environ, "TT_HOME": str(tmp_path / "home")}
    done = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"
