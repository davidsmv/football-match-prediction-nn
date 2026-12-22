import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


def add_project_root_to_python_path(project_name):
    project_root = Path.cwd().resolve()
    while (
        project_root.name != project_name
        and project_root != project_root.parent
    ):
        project_root = project_root.parent

    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
