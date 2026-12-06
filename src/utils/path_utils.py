import sys
from pathlib import Path


def add_project_root_to_python_path(project_name):
    project_root = Path.cwd().resolve()
    while (
        project_root.name != project_name
        and project_root != project_root.parent
    ):
        project_root = project_root.parent

    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))


def get_data_directory(data_dir="data"):
    path = Path(__file__).resolve().parent.parent / data_dir

    if not path.is_dir():
        raise FileNotFoundError(f"Data directory not found: {path}")

    return path
